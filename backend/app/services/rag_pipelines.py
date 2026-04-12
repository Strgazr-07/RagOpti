"""
RAG Pipeline Manager — v2.1 (performance-optimised)
Four pipelines with different retrieval strategies:

  A  Baseline       — dense retrieval                             (control)
  B  Hybrid Search  — BM25 + dense via RRF                        (best practice)
  C  HyDE           — hypothetical-doc query expansion + dense    (2023+ technique)
  D  Multi-query    — N query variants + hybrid + reranking       (highest recall)

Performance optimisations vs v2.0:
  • Query embedding is computed ONCE and shared across all pipelines
  • Pipelines A + B run in parallel (no LLM query-expansion step)
  • HyDE generates 1 doc instead of 3; multi-query uses 2 variants instead of 3
  • Lighter model used for query rewriting (saves ~60% per rewrite call)
"""

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
import numpy as np
import os

from app.services.document_processor import DocumentProcessor
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.llm_service import LLMService
from app.services.query_rewriter import QueryRewriter
from app.services.logging_config import get_logger

logger = get_logger(__name__)


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    name: str
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    reranking_enabled: bool
    top_k: int
    description: str
    chunking_strategy: str = "fixed"
    retrieval_strategy: str = "dense"


@dataclass
class PipelineResult:
    pipeline_name: str
    config: PipelineConfig
    response: str
    retrieved_chunks: List[Dict[str, Any]]
    latency_ms: float
    token_count: int
    cost_estimate: float


@dataclass
class UserPipelinePreference:
    query: str
    preferred_pipeline: str
    timestamp: float


@dataclass
class CustomPipelineConfig:
    name: str
    source_pipelines: List[str]
    fusion_strategy: str
    description: str


# ── Abstract base ─────────────────────────────────────────────────────────────

class RAGPipeline(ABC):
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.document_processor = DocumentProcessor()
        self.embedding_service = EmbeddingService(config.embedding_model)
        self.vector_store = VectorStore()
        self.llm_service = LLMService()

    @abstractmethod
    async def query(
        self, session_id: str, query_text: str, shared_store_key: str,
        precomputed_query_vec: Optional[List[float]] = None,
    ) -> PipelineResult:
        ...

    def _build_context(self, chunks: List[Dict[str, Any]], max_chars: int = 2600) -> str:
        if not chunks:
            return "No relevant context found in the documents."
        parts: List[str] = []
        total = 0
        for i, chunk in enumerate(chunks):
            content = chunk.get("content", chunk.get("document", {}).get("content", ""))
            if not content or len(content.strip()) < 20:
                continue
            score = chunk.get("score", 0)
            entry = f"[Excerpt {i+1}] (score={score:.3f}):\n{content.strip()[:420]}"
            if total + len(entry) > max_chars:
                break
            parts.append(entry)
            total += len(entry) + 10
        return "\n\n".join(parts) if parts else "No relevant context found."

    def _cost(self, token_count: int) -> float:
        pricing = {
            "nomic-embed-text": 0.0, "cohere-embed-v3": 0.0001,
            "sentence-transformers": 0.0, "gemini-embedding": 0.0,
        }
        return (token_count / 1000) * pricing.get(self.config.embedding_model, 0.0)

    def _dedup_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen: set = set()
        out: List[Dict[str, Any]] = []
        for c in chunks:
            key = c.get("content", "")[:100]
            if key not in seen:
                seen.add(key)
                out.append(c)
        return out


# ── Pipeline A: Baseline ──────────────────────────────────────────────────────

class BaselinePipeline(RAGPipeline):
    async def query(self, session_id, query_text, shared_store_key,
                    precomputed_query_vec=None):
        start = time.time()
        q_vec = precomputed_query_vec or await self.embedding_service.embed_query(query_text)
        raw = await self.vector_store.search(
            store_key=shared_store_key, query_vector=q_vec,
            top_k=self.config.top_k * 2, threshold=0.01,
        )
        retrieved = raw[: self.config.top_k]
        context = self._build_context(retrieved)
        response, tokens = await self.llm_service.generate_response(query_text, context)
        latency = (time.time() - start) * 1000
        logger.info("[%s] done in %.0f ms", self.config.name, latency)
        return PipelineResult(
            pipeline_name=self.config.name, config=self.config,
            response=response, retrieved_chunks=retrieved,
            latency_ms=latency, token_count=tokens, cost_estimate=self._cost(tokens),
        )


# ── Pipeline B: Hybrid Search ────────────────────────────────────────────────

class HybridSearchPipeline(RAGPipeline):
    async def query(self, session_id, query_text, shared_store_key,
                    precomputed_query_vec=None):
        start = time.time()
        q_vec = precomputed_query_vec or await self.embedding_service.embed_query(query_text)
        retrieved = await self.vector_store.hybrid_search(
            store_key=shared_store_key, query=query_text,
            query_vector=q_vec, top_k=self.config.top_k,
        )
        context = self._build_context(retrieved)
        response, tokens = await self.llm_service.generate_response(query_text, context)
        latency = (time.time() - start) * 1000
        logger.info("[%s] done in %.0f ms", self.config.name, latency)
        return PipelineResult(
            pipeline_name=self.config.name, config=self.config,
            response=response, retrieved_chunks=retrieved,
            latency_ms=latency, token_count=tokens, cost_estimate=self._cost(tokens),
        )


# ── Pipeline C: HyDE ─────────────────────────────────────────────────────────

class HyDEPipeline(RAGPipeline):
    def __init__(self, config):
        super().__init__(config)
        self.query_rewriter = QueryRewriter()

    async def query(self, session_id, query_text, shared_store_key,
                    precomputed_query_vec=None):
        start = time.time()
        # Generate ONE hypothetical doc (fast) and embed it
        hypo_docs = await self.query_rewriter.generate_hypothetical_documents(query_text)
        hyde_vec = await self.embedding_service.embed_hyde(hypo_docs)
        raw = await self.vector_store.search(
            store_key=shared_store_key, query_vector=hyde_vec,
            top_k=self.config.top_k * 2, threshold=0.01,
        )
        retrieved = raw[: self.config.top_k]
        context = self._build_context(retrieved)
        response, tokens = await self.llm_service.generate_response(query_text, context)
        latency = (time.time() - start) * 1000
        logger.info("[%s] done in %.0f ms", self.config.name, latency)
        return PipelineResult(
            pipeline_name=self.config.name, config=self.config,
            response=response, retrieved_chunks=retrieved,
            latency_ms=latency, token_count=tokens, cost_estimate=self._cost(tokens),
        )


# ── Pipeline D: Multi-query + Reranking ──────────────────────────────────────

class MultiQueryPipeline(RAGPipeline):
    def __init__(self, config):
        super().__init__(config)
        self.query_rewriter = QueryRewriter()

    async def query(self, session_id, query_text, shared_store_key,
                    precomputed_query_vec=None):
        start = time.time()
        variants = await self.query_rewriter.generate_query_variants(query_text)

        variant_vecs: List[List[float]] = []
        embed_tasks = []
        embed_indexes = []
        for idx, variant in enumerate(variants):
            if precomputed_query_vec is not None and variant.strip().lower() == query_text.strip().lower():
                variant_vecs.append(precomputed_query_vec)
            else:
                variant_vecs.append([])
                embed_tasks.append(self.embedding_service.embed_query(variant))
                embed_indexes.append(idx)

        if embed_tasks:
            embedded = await asyncio.gather(*embed_tasks)
            for idx, vec in zip(embed_indexes, embedded):
                variant_vecs[idx] = vec

        # Hybrid search for every variant in parallel
        search_tasks = [
            self.vector_store.hybrid_search(
                store_key=shared_store_key, query=v,
                query_vector=vec, top_k=self.config.top_k,
            )
            for v, vec in zip(variants, variant_vecs)
        ]
        all_hits = await asyncio.gather(*search_tasks)
        all_chunks = [chunk for hits in all_hits for chunk in hits]

        unique = self._dedup_chunks(all_chunks)
        if self.config.reranking_enabled and unique:
            unique = await self.llm_service.rerank_documents(
                query=query_text, documents=unique, top_k=self.config.top_k,
            )
        else:
            unique = unique[: self.config.top_k]

        context = self._build_context(unique)
        response, tokens = await self.llm_service.generate_response(query_text, context)
        latency = (time.time() - start) * 1000
        logger.info("[%s] done in %.0f ms", self.config.name, latency)
        return PipelineResult(
            pipeline_name=self.config.name, config=self.config,
            response=response, retrieved_chunks=unique,
            latency_ms=latency, token_count=tokens, cost_estimate=self._cost(tokens),
        )


# ── Manager ───────────────────────────────────────────────────────────────────

class RAGPipelineManager:
    def __init__(self):
        self.pipelines: Dict[str, RAGPipeline] = {}
        self._shared_store_keys: Dict[str, str] = {}
        self._user_preferences: Dict[str, List[UserPipelinePreference]] = {}
        self._custom_pipelines: Dict[str, Dict[str, CustomPipelineConfig]] = {}
        self._init_pipelines()

    def _init_pipelines(self):
        emb = os.getenv("RAG_EMBEDDING_MODEL", "nomic-embed-text")
        sz, ov = 512, 50
        configs = [
            PipelineConfig(name="pipeline_a_baseline", chunk_size=sz, chunk_overlap=ov,
                           embedding_model=emb, reranking_enabled=False, top_k=5,
                           description="Baseline: dense cosine retrieval, fixed chunking (control)",
                           retrieval_strategy="dense"),
            PipelineConfig(name="pipeline_b_hybrid", chunk_size=sz, chunk_overlap=ov,
                           embedding_model=emb, reranking_enabled=False, top_k=5,
                           description="Hybrid: BM25 + dense fusion via RRF (2024 best practice)",
                           retrieval_strategy="hybrid"),
            PipelineConfig(name="pipeline_c_hyde", chunk_size=sz, chunk_overlap=ov,
                           embedding_model=emb, reranking_enabled=False, top_k=5,
                           description="HyDE: hypothetical-document query expansion + dense retrieval",
                           retrieval_strategy="hyde"),
            PipelineConfig(name="pipeline_d_multiquery", chunk_size=sz, chunk_overlap=ov,
                           embedding_model=emb, reranking_enabled=True, top_k=5,
                           description="Multi-query: N query variants + hybrid search + FlashRank reranking",
                           retrieval_strategy="multiquery"),
        ]
        cls_map = {"dense": BaselinePipeline, "hybrid": HybridSearchPipeline,
                   "hyde": HyDEPipeline, "multiquery": MultiQueryPipeline}
        for c in configs:
            self.pipelines[c.name] = cls_map[c.retrieval_strategy](c)
        logger.info("Initialised %d RAG pipelines", len(self.pipelines))

    # ── Indexing ──────────────────────────────────────────────────────────

    async def index_documents(self, session_id, documents):
        shared_key = f"{session_id}_shared"
        first = list(self.pipelines.values())[0]
        all_chunks = []
        for doc in documents:
            chunks = first.document_processor.chunk_text(
                text=doc["content"], chunk_size=first.config.chunk_size,
                chunk_overlap=first.config.chunk_overlap, doc_id=doc["doc_id"],
                filename=doc.get("filename", ""), strategy=first.config.chunking_strategy,
            )
            all_chunks.extend(chunks)
        embeddings = await first.embedding_service.embed_texts([c.content for c in all_chunks])
        await first.vector_store.add_vectors(
            store_key=shared_key, vectors=embeddings,
            documents=[asdict(c) for c in all_chunks],
        )
        self._shared_store_keys[session_id] = shared_key
        logger.info("Indexed %d chunks for session %s", len(all_chunks), session_id)

    # ── Querying (optimised) ──────────────────────────────────────────────

    async def run_all_pipelines(self, session_id, query):
        """
        Run all 4 pipelines with performance optimisations:
          1. Embed the query ONCE and share across all pipelines.
          2. Run all pipelines concurrently under the shared Ollama concurrency cap.
        """
        shared_key = self._shared_store_keys.get(session_id, f"{session_id}_shared")
        t0 = time.time()

        # 1. Single query embedding shared by every pipeline.
        emb_svc = list(self.pipelines.values())[0].embedding_service
        query_vec = await emb_svc.embed_query(query)
        logger.info("Query embedded in %.0f ms", (time.time() - t0) * 1000)

        pipeline_names = list(self.pipelines.keys())
        tasks = [
            self.pipelines[name].query(session_id, query, shared_key, precomputed_query_vec=query_vec)
            for name in pipeline_names
        ]

        results: List[PipelineResult] = []
        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        for name, res in zip(pipeline_names, gathered):
            if isinstance(res, Exception):
                logger.error("Pipeline %s failed: %s", name, res)
            else:
                results.append(res)

        logger.info("All pipelines done in %.1f s", time.time() - t0)
        return results

    async def run_specific_pipelines(self, session_id, query, pipeline_names):
        shared_key = self._shared_store_keys.get(session_id, f"{session_id}_shared")
        emb_svc = list(self.pipelines.values())[0].embedding_service
        query_vec = await emb_svc.embed_query(query)
        selected_names = [name for name in pipeline_names if name in self.pipelines]
        tasks = [
            self.pipelines[name].query(session_id, query, shared_key, query_vec)
            for name in selected_names
        ]
        results = []
        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        for name, res in zip(selected_names, gathered):
            if isinstance(res, Exception):
                logger.error("Pipeline %s failed: %s", name, res)
            else:
                results.append(res)
        return results

    async def cleanup_session(self, session_id):
        first = list(self.pipelines.values())[0]
        await first.vector_store.delete_store(f"{session_id}_shared")
        self._shared_store_keys.pop(session_id, None)

    def get_pipeline_configs(self):
        return [
            {"name": p.config.name, "description": p.config.description,
             "chunk_size": p.config.chunk_size, "chunk_overlap": p.config.chunk_overlap,
             "embedding_model": p.config.embedding_model,
             "reranking_enabled": p.config.reranking_enabled, "top_k": p.config.top_k,
             "chunking_strategy": p.config.chunking_strategy,
             "retrieval_strategy": p.config.retrieval_strategy}
            for p in self.pipelines.values()
        ]

    # ── Preferences & custom pipelines ────────────────────────────────────

    def record_preference(self, session_id, query, preferred_pipeline):
        self._user_preferences.setdefault(session_id, []).append(
            UserPipelinePreference(query=query, preferred_pipeline=preferred_pipeline, timestamp=time.time()))

    def get_preferences(self, session_id):
        return [{"query": p.query, "preferred_pipeline": p.preferred_pipeline, "timestamp": p.timestamp}
                for p in self._user_preferences.get(session_id, [])]

    def analyze_preferences(self, session_id):
        prefs = self._user_preferences.get(session_id, [])
        if not prefs:
            return {"error": "No preferences recorded yet"}
        counts: Dict[str, int] = {}
        for p in prefs:
            counts[p.preferred_pipeline] = counts.get(p.preferred_pipeline, 0) + 1
        top2 = [p[0] for p in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:2]]
        return {"total_queries": len(prefs), "pipeline_selection_counts": counts,
                "top_pipelines": top2, "recommended_config": self._derive_optimal_config(top2)}

    def _derive_optimal_config(self, preferred):
        configs = [self.pipelines[n].config for n in preferred if n in self.pipelines]
        if not configs:
            return {}
        return {"suggested_top_k": int(np.mean([c.top_k for c in configs])),
                "suggested_reranking": any(c.reranking_enabled for c in configs),
                "preferred_retrieval_strategies": list({c.retrieval_strategy for c in configs}),
                "based_on_pipelines": preferred}

    def create_custom_pipeline(self, session_id, name, source_pipelines, fusion_strategy="synthesize"):
        valid = [p for p in source_pipelines if p in self.pipelines]
        if len(valid) < 2:
            raise ValueError(f"Need at least 2 valid source pipelines. Got: {source_pipelines}")
        cfg = CustomPipelineConfig(name=name, source_pipelines=valid,
                                   fusion_strategy=fusion_strategy,
                                   description=f"Fusion of {', '.join(valid)} via {fusion_strategy}")
        self._custom_pipelines.setdefault(session_id, {})[name] = cfg
        return cfg

    def get_custom_pipelines(self, session_id):
        return [{"name": c.name, "source_pipelines": c.source_pipelines,
                 "fusion_strategy": c.fusion_strategy, "description": c.description}
                for c in self._custom_pipelines.get(session_id, {}).values()]

    async def run_custom_pipeline(self, session_id, custom_pipeline_name, query, existing_results=None):
        if session_id not in self._custom_pipelines:
            raise ValueError(f"No custom pipelines for session {session_id}")
        cfg = self._custom_pipelines[session_id].get(custom_pipeline_name)
        if not cfg:
            raise ValueError(f"Custom pipeline '{custom_pipeline_name}' not found")
        start = time.time()
        if existing_results:
            src = {r.pipeline_name: r for r in existing_results}
        else:
            shared_key = self._shared_store_keys.get(session_id, f"{session_id}_shared")
            src = {}
            for pn in cfg.source_pipelines:
                if pn in self.pipelines:
                    src[pn] = await self.pipelines[pn].query(session_id, query, shared_key)
        to_fuse = [src[n] for n in cfg.source_pipelines if n in src]
        if len(to_fuse) < 2:
            raise ValueError("Could not gather results from source pipelines")
        llm = LLMService()
        if cfg.fusion_strategy == "synthesize":
            resp, tok = await self._synthesize(query, to_fuse, llm)
        elif cfg.fusion_strategy == "best_of":
            resp, tok = await self._best_of(query, to_fuse, llm)
        else:
            resp, tok = self._vote(to_fuse)
        all_chunks = []
        seen = set()
        for r in to_fuse:
            for ch in r.retrieved_chunks:
                k = ch.get("content", "")[:80]
                if k not in seen:
                    seen.add(k); all_chunks.append(ch)
        return PipelineResult(
            pipeline_name=custom_pipeline_name,
            config=PipelineConfig(name=custom_pipeline_name, chunk_size=512, chunk_overlap=50,
                                  embedding_model="fusion", reranking_enabled=True,
                                  top_k=len(all_chunks), description=cfg.description),
            response=resp, retrieved_chunks=all_chunks[:10],
            latency_ms=(time.time() - start) * 1000, token_count=tok, cost_estimate=0.0)

    async def _synthesize(self, query, results, llm):
        combined = "\n\n".join(f"=== {r.pipeline_name} ===\n{r.response}" for r in results)
        return await llm.generate_response(
            query=query, context=f"Answers:\n{combined}\n\nSynthesise into ONE accurate answer:",
            system_prompt="Synthesise multiple answers into one clear, accurate response.")

    async def _best_of(self, query, results, llm):
        opts = "\n\n".join(f"[{i+1}]\n{r.response}" for i, r in enumerate(results))
        return await llm.generate_response(
            query=query, context=f"Question: {query}\n{opts}\n\nReturn ONLY the best answer verbatim.",
            system_prompt="Select the most accurate answer.")

    def _vote(self, results):
        best = max(results, key=lambda r: len(r.response))
        return best.response, best.token_count
