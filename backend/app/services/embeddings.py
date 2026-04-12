"""
Embedding Service
Supports four backends, selected via RAG_EMBEDDING_MODEL env var:

  "nomic-embed-text"      → Ollama local embeddings (default, no API key)
  "cohere-embed-v3"       → Cohere cloud API
  "sentence-transformers" → Local HuggingFace model via sentence-transformers
  "gemini-embedding"      → Google Gemini API
"""

import asyncio
import os
from abc import ABC, abstractmethod
from typing import List

import httpx
import numpy as np

from app.services.logging_config import get_logger

logger = get_logger(__name__)


# ── Abstract base ─────────────────────────────────────────────────────────────

class BaseEmbedder(ABC):
    dimensions: int = 768

    @abstractmethod
    async def embed(self, texts: List[str]) -> List[List[float]]:
        ...

    @abstractmethod
    async def embed_query(self, query: str) -> List[float]:
        ...

    def _mock(self) -> List[float]:
        return list(np.random.randn(self.dimensions).astype(float))


# ── Ollama (nomic-embed-text) ─────────────────────────────────────────────────

class OllamaEmbedder(BaseEmbedder):
    """
    Local embeddings via Ollama.
    Pull the model first: `ollama pull nomic-embed-text`
    Produces 768-dim vectors; fast, private, free.
    """

    dimensions = 768

    def __init__(self, model: str = "nomic-embed-text"):
        self.model = model
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    async def _embed_one(self, client: httpx.AsyncClient, text: str) -> List[float]:
        try:
            resp = await client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=30.0,
            )
            resp.raise_for_status()
            return resp.json()["embedding"]
        except Exception as exc:
            logger.error("Ollama embed error: %s", exc)
            return self._mock()

    async def embed(self, texts: List[str]) -> List[List[float]]:
        async with httpx.AsyncClient() as client:
            # Batch with small concurrency to avoid overwhelming Ollama
            sem = asyncio.Semaphore(4)

            async def bounded(t):
                async with sem:
                    return await self._embed_one(client, t)

            results = await asyncio.gather(*[bounded(t) for t in texts])

        # Infer dimension from first successful response
        for r in results:
            if r:
                self.dimensions = len(r)
                break

        logger.info("Ollama: embedded %d texts (%d dims)", len(texts), self.dimensions)
        return list(results)

    async def embed_query(self, query: str) -> List[float]:
        async with httpx.AsyncClient() as client:
            return await self._embed_one(client, query)


# ── Cohere ────────────────────────────────────────────────────────────────────

class CohereEmbedder(BaseEmbedder):
    """Cohere embed-english-v3.0  (1024-dim)."""

    dimensions = 1024

    def __init__(self, model: str = "embed-english-v3.0"):
        self.model = "embed-english-v3.0"
        self.api_key = os.getenv("COHERE_API_KEY", "")
        self.base_url = "https://api.cohere.com/v2/embed"
        self.batch_size = 48

    async def embed(self, texts: List[str]) -> List[List[float]]:
        if not self.api_key:
            logger.warning("COHERE_API_KEY not set; returning mock embeddings.")
            return [self._mock() for _ in texts]

        all_embeddings: List[List[float]] = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size

        for batch_num, i in enumerate(range(0, len(texts), self.batch_size)):
            batch = texts[i : i + self.batch_size]
            embeddings = await self._embed_batch(batch, batch_num + 1, total_batches)
            all_embeddings.extend(embeddings)
            if i + self.batch_size < len(texts):
                await asyncio.sleep(2.0)

        return all_embeddings

    async def _embed_batch(
        self, texts: List[str], batch_num: int, total: int, retries: int = 5
    ) -> List[List[float]]:
        for attempt in range(retries):
            async with httpx.AsyncClient() as client:
                try:
                    resp = await client.post(
                        self.base_url,
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "texts": texts,
                            "model": self.model,
                            "input_type": "search_document",
                            "embedding_types": ["float"],
                        },
                        timeout=60.0,
                    )
                    if resp.status_code == 429:
                        wait = (attempt + 1) * 5
                        logger.warning("Cohere rate-limited; retrying in %ds", wait)
                        await asyncio.sleep(wait)
                        continue
                    resp.raise_for_status()
                    logger.info("Cohere: embedded batch %d/%d", batch_num, total)
                    return resp.json()["embeddings"]["float"]
                except Exception as exc:
                    logger.error("Cohere embed error (attempt %d): %s", attempt + 1, exc)
                    if attempt < retries - 1:
                        await asyncio.sleep((attempt + 1) * 5)
        return [self._mock() for _ in texts]

    async def embed_query(self, query: str) -> List[float]:
        if not self.api_key:
            return self._mock()
        async with httpx.AsyncClient() as client:
            try:
                resp = await client.post(
                    self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "texts": [query],
                        "model": self.model,
                        "input_type": "search_query",
                        "embedding_types": ["float"],
                    },
                    timeout=60.0,
                )
                resp.raise_for_status()
                return resp.json()["embeddings"]["float"][0]
            except Exception as exc:
                logger.error("Cohere query embed error: %s", exc)
                return self._mock()


# ── Sentence-Transformers (local HuggingFace) ─────────────────────────────────

class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Local HuggingFace model — no API key, auto-downloads on first use.
    Default: nomic-ai/nomic-embed-text-v1.5  (768-dim, strong quality)
    """

    dimensions = 768

    def __init__(self, model: str = None):
        self.model_name = model or os.getenv(
            "SENTENCE_TRANSFORMER_MODEL", "nomic-ai/nomic-embed-text-v1.5"
        )
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                self._model = SentenceTransformer(
                    self.model_name, trust_remote_code=True
                )
                self.dimensions = self._model.get_sentence_embedding_dimension()
                logger.info("SentenceTransformer loaded: %s (%d dims)", self.model_name, self.dimensions)
            except Exception as exc:
                logger.error("SentenceTransformer load failed: %s", exc)

    async def embed(self, texts: List[str]) -> List[List[float]]:
        self._load()
        if self._model is None:
            return [self._mock() for _ in texts]
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, lambda: self._model.encode(texts, show_progress_bar=False).tolist()
        )
        return embeddings

    async def embed_query(self, query: str) -> List[float]:
        result = await self.embed([query])
        return result[0]


# ── Google Gemini ─────────────────────────────────────────────────────────────

class GeminiEmbedder(BaseEmbedder):
    """Google Gemini gemini-embedding-001 (3072-dim, rate-limited to 14 RPM)."""

    dimensions = 3072

    def __init__(self, model: str = "gemini-embedding-001"):
        self.model = "gemini-embedding-001"
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self.min_delay = 60.0 / 14  # 14 RPM limit

    async def embed(self, texts: List[str]) -> List[List[float]]:
        if not self.api_key:
            logger.warning("GEMINI_API_KEY not set; returning mock embeddings.")
            return [self._mock() for _ in texts]

        embeddings: List[List[float]] = []
        async with httpx.AsyncClient() as client:
            for i, text in enumerate(texts):
                emb = await self._embed_one(client, text, "RETRIEVAL_DOCUMENT", i, len(texts))
                embeddings.append(emb)
                if i < len(texts) - 1:
                    await asyncio.sleep(self.min_delay)
        return embeddings

    async def _embed_one(
        self, client, text, task_type, idx, total, retries=3
    ) -> List[float]:
        for attempt in range(retries):
            try:
                resp = await client.post(
                    f"{self.base_url}/{self.model}:embedContent?key={self.api_key}",
                    json={
                        "model": f"models/{self.model}",
                        "content": {"parts": [{"text": text[:2048]}]},
                        "taskType": task_type,
                    },
                    timeout=30.0,
                )
                if resp.status_code == 429:
                    await asyncio.sleep((attempt + 1) * 10)
                    continue
                resp.raise_for_status()
                return resp.json()["embedding"]["values"]
            except Exception as exc:
                logger.error("Gemini embed error (attempt %d): %s", attempt + 1, exc)
                if attempt < retries - 1:
                    await asyncio.sleep((attempt + 1) * 5)
        return self._mock()

    async def embed_query(self, query: str) -> List[float]:
        if not self.api_key:
            return self._mock()
        async with httpx.AsyncClient() as client:
            return await self._embed_one(client, query, "RETRIEVAL_QUERY", 0, 1)


# ── Unified service ───────────────────────────────────────────────────────────

class EmbeddingService:
    """
    Factory wrapper.  Choose backend via RAG_EMBEDDING_MODEL env var.
    Supports HyDE: embed a list of hypothetical docs and return the centroid.
    """

    _MAP = {
        "nomic-embed-text": OllamaEmbedder,
        "nomic-embed-text:latest": OllamaEmbedder,
        "cohere-embed-v3": CohereEmbedder,
        "sentence-transformers": SentenceTransformerEmbedder,
        "gemini-embedding": GeminiEmbedder,
        "gemini-embedding-001": GeminiEmbedder,
        "text-embedding-004": GeminiEmbedder,
    }

    def __init__(self, model: str = None):
        model = model or os.getenv("RAG_EMBEDDING_MODEL", "nomic-embed-text")
        self.model = model
        cls = self._MAP.get(model, OllamaEmbedder)
        self.embedder = cls()
        logger.info("EmbeddingService: using %s (%s)", cls.__name__, model)

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return await self.embedder.embed(texts)

    async def embed_query(self, query: str) -> List[float]:
        return await self.embedder.embed_query(query)

    async def embed_hyde(self, hypothetical_docs: List[str]) -> List[float]:
        """
        Embed a list of HyDE hypothetical documents and return their centroid
        vector to use as the query embedding.
        """
        if not hypothetical_docs:
            raise ValueError("hypothetical_docs must not be empty")
        embeddings = await self.embedder.embed(hypothetical_docs)
        arr = np.array(embeddings)
        centroid = arr.mean(axis=0)
        # L2-normalise so cosine search still works correctly
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid /= norm
        return centroid.tolist()
