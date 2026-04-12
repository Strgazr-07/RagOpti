"""
Vector Store Service
Qdrant-based persistent vector storage with:
  • Dense cosine-similarity search (original)
  • Hybrid BM25 + dense search fused via Reciprocal Rank Fusion (RRF)

Hybrid search is the current best-practice for RAG retrieval (2024-2026).
BM25 is computed in-memory with rank-bm25; no extra infrastructure needed.
"""

import os
import uuid
from typing import List, Dict, Any, Optional
import asyncio

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
)

from app.services.logging_config import get_logger

logger = get_logger(__name__)

# ── singleton Qdrant client ───────────────────────────────────────────────────
_global_qdrant_client: Optional[QdrantClient] = None
_global_lock = asyncio.Lock()


def _get_global_client(persist_directory: str) -> QdrantClient:
    global _global_qdrant_client
    if _global_qdrant_client is None:
        os.makedirs(persist_directory, exist_ok=True)
        _global_qdrant_client = QdrantClient(path=persist_directory)
        logger.info("Qdrant initialised at %s", persist_directory)
    return _global_qdrant_client


# ── BM25 in-memory index ──────────────────────────────────────────────────────
# Stored per collection so hybrid search can reuse the same tokenised corpus.
_bm25_indexes: Dict[str, Any] = {}   # collection_name -> BM25Okapi
_bm25_docs: Dict[str, List[str]] = {}  # collection_name -> [content, ...]
_bm25_ids: Dict[str, List[str]] = {}   # collection_name -> [doc_id, ...]


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


def _update_bm25(collection_name: str, contents: List[str], doc_ids: List[str]) -> None:
    """Append new documents to the BM25 index for *collection_name*."""
    try:
        from rank_bm25 import BM25Okapi  # type: ignore
    except ImportError:
        logger.warning("rank-bm25 not installed; BM25 hybrid search disabled.")
        return

    existing_contents = _bm25_docs.get(collection_name, [])
    existing_ids = _bm25_ids.get(collection_name, [])

    all_contents = existing_contents + contents
    all_ids = existing_ids + doc_ids

    tokenised = [_tokenize(c) for c in all_contents]
    _bm25_indexes[collection_name] = BM25Okapi(tokenised)
    _bm25_docs[collection_name] = all_contents
    _bm25_ids[collection_name] = all_ids


def _bm25_search(
    collection_name: str,
    query: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    """Return ranked doc_ids + BM25 scores.  Empty list if index unavailable."""
    index = _bm25_indexes.get(collection_name)
    if index is None:
        return []
    scores = index.get_scores(_tokenize(query))
    ids = _bm25_ids.get(collection_name, [])
    ranked = sorted(
        enumerate(scores), key=lambda x: x[1], reverse=True
    )[:top_k]
    return [{"doc_id": ids[i], "bm25_score": float(s)} for i, s in ranked if s > 0]


def _reciprocal_rank_fusion(
    dense_hits: List[Dict[str, Any]],
    sparse_hits: List[Dict[str, Any]],
    k: int = 60,
) -> List[Dict[str, Any]]:
    """
    Combine dense and BM25 ranked lists via RRF.
    RRF score = 1/(k + rank_dense) + 1/(k + rank_sparse)
    """
    rrf: Dict[str, float] = {}
    meta: Dict[str, Dict] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        did = hit["doc_id"]
        rrf[did] = rrf.get(did, 0.0) + 1.0 / (k + rank)
        meta[did] = hit

    for rank, hit in enumerate(sparse_hits, start=1):
        did = hit["doc_id"]
        rrf[did] = rrf.get(did, 0.0) + 1.0 / (k + rank)
        if did not in meta:
            meta[did] = hit

    merged = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
    result = []
    for did, score in merged:
        entry = meta[did].copy()
        entry["score"] = score
        result.append(entry)
    return result


# ── VectorStore ───────────────────────────────────────────────────────────────

class VectorStore:
    """Qdrant-based persistent vector store with optional hybrid BM25+dense search."""

    def __init__(self, persist_directory: str = None):
        self.persist_directory = persist_directory or os.getenv(
            "QDRANT_PERSIST_DIR", "./data/qdrant_db"
        )

    def _client(self) -> QdrantClient:
        return _get_global_client(self.persist_directory)

    @staticmethod
    def _sanitize(name: str) -> str:
        sanitized = (
            name.replace(":", "_")
            .replace("/", "_")
            .replace(" ", "_")
            .replace("-", "_")
            .lower()
        )
        if sanitized and not sanitized[0].isalpha():
            sanitized = f"col_{sanitized}"
        return sanitized

    # ------------------------------------------------------------------ #
    #  Write                                                               #
    # ------------------------------------------------------------------ #

    async def add_vectors(
        self,
        store_key: str,
        vectors: List[List[float]],
        documents: List[Dict[str, Any]],
    ) -> None:
        """Upsert dense vectors into Qdrant and update the BM25 index."""
        if not vectors or not documents:
            return

        async with _global_lock:
            client = self._client()
            col = self._sanitize(store_key)
            dim = len(vectors[0])

            existing = {c.name for c in client.get_collections().collections}
            if col not in existing:
                client.create_collection(
                    collection_name=col,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )
                logger.info("Qdrant: created collection '%s' (%d dims)", col, dim)

            points = []
            contents: List[str] = []
            point_ids: List[str] = []

            for vec, doc in zip(vectors, documents):
                pid = str(uuid.uuid4())
                payload = {
                    "content": doc.get("content", ""),
                    "doc_id": doc.get("doc_id", ""),
                    "chunk_id": doc.get("chunk_id", ""),
                    "filename": doc.get("filename", ""),
                    "chunk_index": doc.get("chunk_index", 0),
                    "source": doc.get("source", ""),
                }
                points.append(PointStruct(id=pid, vector=vec, payload=payload))
                contents.append(payload["content"])
                point_ids.append(pid)

            client.upsert(collection_name=col, points=points)
            _update_bm25(col, contents, point_ids)
            logger.info("Qdrant: upserted %d vectors into '%s'", len(points), col)

    # ------------------------------------------------------------------ #
    #  Dense search                                                        #
    # ------------------------------------------------------------------ #

    async def search(
        self,
        store_key: str,
        query_vector: List[float],
        top_k: int = 5,
        threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Pure dense cosine-similarity search (Pipeline A baseline)."""
        client = self._client()
        col = self._sanitize(store_key)

        existing = {c.name for c in client.get_collections().collections}
        if col not in existing:
            logger.warning("Qdrant: collection '%s' not found", col)
            return []

        try:
            results = client.query_points(
                collection_name=col,
                query=query_vector,
                limit=top_k,
                score_threshold=threshold if threshold > 0 else None,
            )
            points = results.points if hasattr(results, "points") else []
        except Exception as exc:
            logger.error("Qdrant dense search error: %s", exc)
            return []

        return [self._hit_to_dict(hit) for hit in points]

    # ------------------------------------------------------------------ #
    #  Hybrid search  (BM25 + dense → RRF)                               #
    # ------------------------------------------------------------------ #

    async def hybrid_search(
        self,
        store_key: str,
        query: str,
        query_vector: List[float],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval: dense cosine + BM25 fused via Reciprocal Rank Fusion.
        Returns results ranked by combined RRF score.
        """
        col = self._sanitize(store_key)

        # Fetch more candidates so fusion has a deep enough pool
        fetch_k = min(top_k * 3, 20)

        dense_hits = await self.search(store_key, query_vector, top_k=fetch_k)
        sparse_hits = _bm25_search(col, query, top_k=fetch_k)

        if not sparse_hits:
            # BM25 unavailable (rank-bm25 not installed or no index yet)
            return dense_hits[:top_k]

        # Normalise doc_id key for dense hits
        for hit in dense_hits:
            if "doc_id" not in hit:
                hit["doc_id"] = hit.get("id", str(uuid.uuid4()))

        # Build a content lookup from dense hits for sparse-only docs
        content_map = {h["doc_id"]: h for h in dense_hits}

        # Fill in content for sparse-only hits from Qdrant payload
        sparse_only = [h for h in sparse_hits if h["doc_id"] not in content_map]
        if sparse_only:
            client = self._client()
            existing = {c.name for c in client.get_collections().collections}
            if col in existing:
                for hit in sparse_only:
                    try:
                        pts = client.retrieve(collection_name=col, ids=[hit["doc_id"]], with_payload=True)
                        if pts:
                            content_map[hit["doc_id"]] = self._hit_to_dict(pts[0])
                    except Exception:
                        pass

        fused = _reciprocal_rank_fusion(dense_hits, sparse_hits)

        output = []
        for entry in fused[:top_k]:
            did = entry["doc_id"]
            base = content_map.get(did, entry)
            base["score"] = entry["score"]
            output.append(base)

        logger.info(
            "Hybrid search: %d dense + %d BM25 → %d fused results",
            len(dense_hits), len(sparse_hits), len(output),
        )
        return output

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _hit_to_dict(hit) -> Dict[str, Any]:
        payload = hit.payload if hasattr(hit, "payload") else {}
        return {
            "document": {
                "content": payload.get("content", ""),
                "metadata": {
                    "doc_id": payload.get("doc_id", ""),
                    "filename": payload.get("filename", ""),
                    "chunk_index": payload.get("chunk_index", 0),
                },
            },
            "content": payload.get("content", ""),
            "score": float(getattr(hit, "score", 0.0)),
            "doc_id": payload.get("chunk_id", str(getattr(hit, "id", ""))),
        }

    async def delete_store(self, store_key: str) -> None:
        async with _global_lock:
            client = self._client()
            col = self._sanitize(store_key)
            try:
                client.delete_collection(collection_name=col)
                _bm25_indexes.pop(col, None)
                _bm25_docs.pop(col, None)
                _bm25_ids.pop(col, None)
                logger.info("Qdrant: deleted collection '%s'", col)
            except Exception as exc:
                logger.warning("Qdrant: could not delete '%s': %s", col, exc)

    async def get_store_stats(self, store_key: str) -> Dict[str, Any]:
        client = self._client()
        col = self._sanitize(store_key)
        try:
            info = client.get_collection(collection_name=col)
            return {
                "exists": True,
                "num_vectors": info.points_count,
                "collection_name": col,
                "vector_size": info.config.params.vectors.size,
                "bm25_indexed": col in _bm25_indexes,
            }
        except Exception:
            return {"exists": False}

    async def collection_exists(self, store_key: str) -> bool:
        client = self._client()
        col = self._sanitize(store_key)
        return col in {c.name for c in client.get_collections().collections}
