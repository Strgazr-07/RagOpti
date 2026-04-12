"""
RAG Pipeline Manager
Implements 4 different RAG strategies for comparison
"""

import asyncio
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
import numpy as np
import os

from app.services.document_processor import DocumentProcessor, DocumentChunk
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.llm_service import LLMService


def _read_positive_int(name: str, default: int) -> int:
    """Read a positive integer environment variable with a safe fallback."""
    try:
        return max(1, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


@dataclass
class PipelineConfig:
    name: str
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    reranking_enabled: bool
    top_k: int
    description: str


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
    """Tracks user's pipeline preference for a query"""
    query: str
    preferred_pipeline: str
    timestamp: float


@dataclass
class CustomPipelineConfig:
    """Configuration for a user-created custom pipeline"""
    name: str
    source_pipelines: List[str]  # The pipelines this was derived from
    fusion_strategy: str  # "best_of", "synthesize", "vote"
    description: str


class RAGPipeline(ABC):
    """Abstract base class for RAG pipelines"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.document_processor = DocumentProcessor()
        self.embedding_service = EmbeddingService(config.embedding_model)
        self.vector_store = VectorStore()
        self.llm_service = LLMService()
    
    @abstractmethod
    async def index(self, session_id: str, documents: List[Dict[str, Any]]) -> None:
        pass
    
    @abstractmethod
    async def query(self, session_id: str, query: str) -> PipelineResult:
        pass


class StandardRAGPipeline(RAGPipeline):
    """Standard RAG pipeline implementation"""
    
    async def index(self, session_id: str, documents: List[Dict[str, Any]], shared_store_key: str = None) -> None:
        """Index documents with configured chunking strategy
        
        Args:
            session_id: The session ID
            documents: List of documents to index
            shared_store_key: If provided, use this key instead of pipeline-specific key (for shared indexing)
        """
        
        all_chunks = []
        for doc in documents:
            chunks = self.document_processor.chunk_text(
                text=doc["content"],
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                doc_id=doc["doc_id"]
            )
            all_chunks.extend(chunks)
        
        # Generate embeddings
        chunk_texts = [c.content for c in all_chunks]
        embeddings = await self.embedding_service.embed_texts(chunk_texts)
        
        # Store in vector store - use shared key if provided
        store_key = shared_store_key or f"{session_id}_{self.config.name}"
        await self.vector_store.add_vectors(
            store_key=store_key,
            vectors=embeddings,
            documents=[asdict(c) for c in all_chunks]
        )
        print(f"[{self.config.name}] Indexed {len(all_chunks)} chunks for session {session_id}")
    
    async def query(
        self,
        session_id: str,
        query: str,
        shared_store_key: str = None,
        precomputed_retrieved: Optional[List[Dict[str, Any]]] = None
    ) -> PipelineResult:
        """Query the pipeline and generate response
        
        Args:
            session_id: The session ID
            query: The user's query
            shared_store_key: If provided, use this key for retrieval (for shared index)
            precomputed_retrieved: Shared retrieval candidates computed once by the manager
        """
        
        start_time = time.time()
        print(f"\n[{self.config.name}] Processing query: '{query[:50]}...'")
        
        if precomputed_retrieved is None:
            query_embedding = await self.embedding_service.embed_query(query)

            store_key = shared_store_key or f"{session_id}_{self.config.name}"
            retrieved = await self.vector_store.search(
                store_key=store_key,
                query_vector=query_embedding,
                top_k=self.config.top_k * 2,
                threshold=0.01
            )
        else:
            retrieved = [chunk.copy() for chunk in precomputed_retrieved]
        
        print(f"[{self.config.name}] Retrieved {len(retrieved)} chunks")
        for i, chunk in enumerate(retrieved[:3]):
            print(f"  Chunk {i+1}: score={chunk.get('score', 0):.3f}, content='{chunk.get('content', '')[:60]}...'")
        
        # Apply reranking if enabled
        if self.config.reranking_enabled and retrieved:
            retrieved = await self._rerank(query, retrieved)
            print(f"[{self.config.name}] After reranking: {len(retrieved)} chunks")
        
        # Take top_k after reranking
        retrieved = retrieved[:self.config.top_k]
        
        # Generate response
        context = self._build_context(retrieved)
        response, token_count = await self.llm_service.generate_response(
            query=query,
            context=context
        )
        
        latency_ms = (time.time() - start_time) * 1000
        print(f"[{self.config.name}] Generated response in {latency_ms:.0f}ms")
        
        # Estimate cost
        cost_estimate = self._calculate_cost(token_count)
        
        return PipelineResult(
            pipeline_name=self.config.name,
            config=self.config,
            response=response,
            retrieved_chunks=retrieved,
            latency_ms=latency_ms,
            token_count=token_count,
            cost_estimate=cost_estimate
        )
    
    async def _rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Rerank documents using cross-encoder or LLM"""
        
        # Simple relevance-based reranking using LLM
        reranked = await self.llm_service.rerank_documents(query, documents)
        return reranked[:self.config.top_k]
    
    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Build context string from retrieved chunks"""
        
        if not chunks:
            return "No relevant context found in the documents."
        
        context_parts = []
        total_length = 0
        max_context_length = 3000  # Increased to 3000 for Qwen 2.5
        
        for i, chunk in enumerate(chunks):
            content = chunk.get("content", chunk.get("document", {}).get("content", ""))
            score = chunk.get("score", 0)
            
            # Only include chunks with meaningful content
            if content and len(content.strip()) > 20:
                # Truncate individual chunks if too long
                chunk_text = content.strip()[:600]
                chunk_entry = f"[Excerpt {i+1}] (Relevance: {score:.2f}):\n{chunk_text}"
                
                # Check if adding this chunk exceeds our limit
                if total_length + len(chunk_entry) > max_context_length:
                    break
                    
                context_parts.append(chunk_entry)
                total_length += len(chunk_entry) + 10  # Account for separators
        
        if not context_parts:
            return "No relevant context found in the documents."
        
        full_context = "\n\n".join(context_parts)
        print(f"Built context with {len(context_parts)} chunks, total length: {len(full_context)}")
        return full_context
    
    def _calculate_cost(self, token_count: int) -> float:
        """Calculate estimated cost based on token usage"""
        
        # Pricing per 1K tokens (approximate)
        pricing = {
            "gemini-embedding": 0.0,  # Free tier for Gemini embeddings
            "text-embedding-004": 0.0,  # Free tier
            "cohere-embed-v3": 0.0001,
            "sentence-transformers": 0.0,  # Local, no API cost
        }
        
        embedding_cost = pricing.get(self.config.embedding_model, 0.0)
        
        # Gemini 1.5 Flash pricing: Free tier with generous limits
        llm_cost = (token_count / 1000) * 0.00  # Free during trial
        
        return embedding_cost + llm_cost


class RAGPipelineManager:
    """Manager for running multiple RAG pipelines in parallel"""
    
    def __init__(self):
        self.pipelines: Dict[str, RAGPipeline] = {}
        self._shared_store_keys: Dict[str, str] = {}
        self._user_preferences: Dict[str, List[UserPipelinePreference]] = {}
        self._custom_pipelines: Dict[str, Dict[str, CustomPipelineConfig]] = {}
        self.pipeline_concurrency = _read_positive_int("PIPELINE_MAX_CONCURRENCY", 2)
        self._initialize_pipelines()
    
    def _initialize_pipelines(self):
        """Initialize pipeline configurations using shared embeddings"""
        
        # All pipelines use the SAME embedding model and chunk size
        # They differ only in retrieval strategy (top_k, reranking)
        # This allows us to index ONCE and query with different strategies
        base_chunk_size = 400
        base_overlap = 40
        embedding_model = os.getenv("RAG_EMBEDDING_MODEL", "cohere-embed-v3")
        
        configs = [
            PipelineConfig(
                name="pipeline_a_balanced",
                chunk_size=base_chunk_size,
                chunk_overlap=base_overlap,
                embedding_model=embedding_model,
                reranking_enabled=False,
                top_k=3,
                description="Fast: Low top_k, no reranking (Speed Focus)"
            ),
            PipelineConfig(
                name="pipeline_b_large_context",
                chunk_size=base_chunk_size,
                chunk_overlap=base_overlap,
                embedding_model=embedding_model,
                reranking_enabled=False,
                top_k=5,
                description="Balanced: More chunks, standard retrieval (General Use)"
            ),
            PipelineConfig(
                name="pipeline_c_reranking",
                chunk_size=base_chunk_size,
                chunk_overlap=base_overlap,
                embedding_model=embedding_model,
                reranking_enabled=True,
                top_k=5,
                description="Precision: Reranking with FlashRank (Accuracy Focus)"
            ),
            PipelineConfig(
                name="pipeline_d_hybrid",
                chunk_size=base_chunk_size,
                chunk_overlap=base_overlap,
                embedding_model=embedding_model,
                reranking_enabled=True,
                top_k=7,
                description="Max Coverage: High top_k + Reranking (Complex Queries)"
            ),
        ]
        
        for config in configs:
            self.pipelines[config.name] = StandardRAGPipeline(config)
    
    async def index_documents(
        self,
        session_id: str,
        documents: List[Dict[str, Any]]
    ) -> None:
        """Index documents ONCE and share across all pipelines (4x faster)"""
        
        print(f"Indexing documents for session {session_id}...")
        
        # Use the first pipeline to index with shared key
        # All pipelines will query from this shared index
        shared_store_key = f"{session_id}_shared"
        first_pipeline = list(self.pipelines.values())[0]
        
        print(f"  Creating shared index (one-time embedding)...")
        await first_pipeline.index(session_id, documents, shared_store_key=shared_store_key)
        
        # Store the shared key for querying
        self._shared_store_keys[session_id] = shared_store_key
        
        print("Indexing complete (shared index created)")
    
    async def run_all_pipelines(
        self,
        session_id: str,
        query: str
    ) -> List[PipelineResult]:
        """Run query through all pipelines using shared retrieval and bounded concurrency."""
        return await self._run_pipelines(session_id, query, list(self.pipelines.keys()))
    
    async def run_specific_pipelines(
        self,
        session_id: str,
        query: str,
        pipeline_names: List[str]
    ) -> List[PipelineResult]:
        """Run only the requested pipelines using shared retrieval candidates."""
        valid_pipeline_names = [name for name in pipeline_names if name in self.pipelines]

        for name in pipeline_names:
            if name not in self.pipelines:
                print(f"Pipeline {name} not found, skipping")

        return await self._run_pipelines(session_id, query, valid_pipeline_names)
    
    def get_pipeline_configs(self) -> List[Dict[str, Any]]:
        """Get all pipeline configurations"""
        
        return [
            {
                "name": p.config.name,
                "description": p.config.description,
                "chunk_size": p.config.chunk_size,
                "chunk_overlap": p.config.chunk_overlap,
                "embedding_model": p.config.embedding_model,
                "reranking_enabled": p.config.reranking_enabled,
                "top_k": p.config.top_k
            }
            for p in self.pipelines.values()
        ]
    
    async def cleanup_session(self, session_id: str) -> None:
        """Clean up session data (shared index)"""
        
        # Delete the shared store
        first_pipeline = list(self.pipelines.values())[0]
        shared_store_key = f"{session_id}_shared"
        await first_pipeline.vector_store.delete_store(shared_store_key)
        
        # Clean up the stored key
        if session_id in self._shared_store_keys:
            del self._shared_store_keys[session_id]
    
    # ==================== CUSTOM PIPELINE FUSION FEATURE ====================
    
    def record_preference(self, session_id: str, query: str, preferred_pipeline: str) -> None:
        """Record user's preferred pipeline for a query"""
        if session_id not in self._user_preferences:
            self._user_preferences[session_id] = []
        
        preference = UserPipelinePreference(
            query=query,
            preferred_pipeline=preferred_pipeline,
            timestamp=time.time()
        )
        self._user_preferences[session_id].append(preference)
        print(f"Recorded preference: {preferred_pipeline} for query '{query[:30]}...'")
    
    def get_preferences(self, session_id: str) -> List[Dict[str, Any]]:
        """Get all recorded preferences for a session"""
        preferences = self._user_preferences.get(session_id, [])
        return [
            {
                "query": p.query,
                "preferred_pipeline": p.preferred_pipeline,
                "timestamp": p.timestamp
            }
            for p in preferences
        ]
    
    def analyze_preferences(self, session_id: str) -> Dict[str, Any]:
        """Analyze user preferences to suggest optimal pipeline configuration"""
        preferences = self._user_preferences.get(session_id, [])
        
        if not preferences:
            return {"error": "No preferences recorded yet"}
        
        # Count pipeline selections
        pipeline_counts = {}
        for pref in preferences:
            name = pref.preferred_pipeline
            pipeline_counts[name] = pipeline_counts.get(name, 0) + 1
        
        # Get the most frequently selected pipelines
        sorted_pipelines = sorted(pipeline_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Analyze what makes the preferred pipelines special
        top_pipelines = [p[0] for p in sorted_pipelines[:2]]  # Top 2
        
        analysis = {
            "total_queries": len(preferences),
            "pipeline_selection_counts": pipeline_counts,
            "top_pipelines": top_pipelines,
            "recommended_config": self._derive_optimal_config(top_pipelines)
        }
        
        return analysis
    
    def _derive_optimal_config(self, preferred_pipelines: List[str]) -> Dict[str, Any]:
        """Derive an optimal configuration based on preferred pipelines"""
        
        if not preferred_pipelines:
            return {}
        
        configs = [self.pipelines[name].config for name in preferred_pipelines if name in self.pipelines]
        
        if not configs:
            return {}
        
        # Average/combine the configurations
        avg_top_k = int(np.mean([c.top_k for c in configs]))
        use_reranking = any(c.reranking_enabled for c in configs)
        
        return {
            "suggested_top_k": avg_top_k,
            "suggested_reranking": use_reranking,
            "based_on_pipelines": preferred_pipelines,
            "reasoning": f"Based on your preference for {', '.join(preferred_pipelines)}"
        }
    
    def create_custom_pipeline(
        self, 
        session_id: str, 
        name: str,
        source_pipelines: List[str],
        fusion_strategy: str = "synthesize"
    ) -> CustomPipelineConfig:
        """Create a custom pipeline that fuses outputs from selected pipelines
        
        Args:
            session_id: The session ID
            name: Name for the custom pipeline
            source_pipelines: List of pipeline names to combine (e.g., ["pipeline_c_reranking", "pipeline_d_hybrid"])
            fusion_strategy: How to combine outputs - "synthesize" (LLM combines), "best_of" (pick best), "vote" (majority)
        
        Returns:
            CustomPipelineConfig for the new pipeline
        """
        
        # Validate source pipelines exist
        valid_sources = [p for p in source_pipelines if p in self.pipelines]
        if len(valid_sources) < 2:
            raise ValueError(f"Need at least 2 valid source pipelines. Got: {source_pipelines}")
        
        # Create custom config
        custom_config = CustomPipelineConfig(
            name=name,
            source_pipelines=valid_sources,
            fusion_strategy=fusion_strategy,
            description=f"Custom fusion of {', '.join(valid_sources)} using {fusion_strategy} strategy"
        )
        
        # Store custom pipelines
        if session_id not in self._custom_pipelines:
            self._custom_pipelines[session_id] = {}
        
        self._custom_pipelines[session_id][name] = custom_config
        print(f"Created custom pipeline '{name}' from {valid_sources}")
        
        return custom_config
    
    async def run_custom_pipeline(
        self,
        session_id: str,
        custom_pipeline_name: str,
        query: str,
        existing_results: List[PipelineResult] = None
    ) -> PipelineResult:
        """Run a custom pipeline by fusing outputs from source pipelines
        
        This doesn't re-run retrieval - it combines existing pipeline outputs!
        
        Args:
            session_id: The session ID
            custom_pipeline_name: Name of the custom pipeline to run
            query: The user's query
            existing_results: Optional pre-computed results from run_all_pipelines
        
        Returns:
            PipelineResult with the fused response
        """
        
        start_time = time.time()
        
        # Get custom pipeline config
        if session_id not in self._custom_pipelines:
            raise ValueError(f"No custom pipelines found for session {session_id}")
        
        custom_config = self._custom_pipelines[session_id].get(custom_pipeline_name)
        if not custom_config:
            raise ValueError(f"Custom pipeline '{custom_pipeline_name}' not found")
        
        print(f"\n[{custom_pipeline_name}] Running custom fusion pipeline...")
        print(f"  Source pipelines: {custom_config.source_pipelines}")
        print(f"  Fusion strategy: {custom_config.fusion_strategy}")
        
        # Get results from source pipelines
        if existing_results:
            # Use provided results
            source_results = {r.pipeline_name: r for r in existing_results}
        else:
            pipeline_results = await self.run_specific_pipelines(
                session_id=session_id,
                query=query,
                pipeline_names=custom_config.source_pipelines
            )
            source_results = {r.pipeline_name: r for r in pipeline_results}
        
        # Get results for our source pipelines
        results_to_fuse = [source_results[name] for name in custom_config.source_pipelines if name in source_results]
        
        if len(results_to_fuse) < 2:
            raise ValueError("Could not get results from source pipelines")
        
        # Fuse the results based on strategy
        if custom_config.fusion_strategy == "synthesize":
            fused_response, token_count = await self._synthesize_responses(query, results_to_fuse)
        elif custom_config.fusion_strategy == "best_of":
            fused_response, token_count = await self._select_best_response(query, results_to_fuse)
        elif custom_config.fusion_strategy == "vote":
            fused_response, token_count = self._vote_on_responses(results_to_fuse)
        else:
            fused_response, token_count = await self._synthesize_responses(query, results_to_fuse)
        
        # Combine retrieved chunks from all source pipelines
        all_chunks = []
        seen_contents = set()
        for result in results_to_fuse:
            for chunk in result.retrieved_chunks:
                content = chunk.get("content", "")
                if content not in seen_contents:
                    seen_contents.add(content)
                    all_chunks.append(chunk)
        
        latency_ms = (time.time() - start_time) * 1000
        print(f"[{custom_pipeline_name}] Generated fused response in {latency_ms:.0f}ms")
        
        # Create a dummy config for the result
        dummy_config = PipelineConfig(
            name=custom_pipeline_name,
            chunk_size=400,
            chunk_overlap=40,
            embedding_model="fusion",
            reranking_enabled=True,
            top_k=len(all_chunks),
            description=custom_config.description
        )
        
        return PipelineResult(
            pipeline_name=custom_pipeline_name,
            config=dummy_config,
            response=fused_response,
            retrieved_chunks=all_chunks[:10],  # Limit chunks in response
            latency_ms=latency_ms,
            token_count=token_count,
            cost_estimate=0.0
        )
    
    async def _synthesize_responses(
        self, 
        query: str, 
        results: List[PipelineResult]
    ) -> tuple[str, int]:
        """Synthesize multiple pipeline responses into one coherent answer"""
        
        # Build a prompt that combines all responses
        responses_text = "\n\n".join([
            f"=== Response from {r.pipeline_name} ===\n{r.response}"
            for r in results
        ])
        
        synthesis_prompt = f"""You are given multiple responses to the same question from different retrieval pipelines.
Your task is to synthesize these into ONE comprehensive, accurate answer.

Question: {query}

{responses_text}

=== Your Task ===
Combine the best parts of each response into a single, comprehensive answer.
If responses conflict, use your judgment to pick the most accurate information.
Keep the answer concise but complete.

Synthesized Answer:"""
        
        llm_service = LLMService()
        response, token_count = await llm_service.generate_response(
            query=query,
            context=synthesis_prompt,
            system_prompt="You are an expert at synthesizing information from multiple sources into clear, accurate answers."
        )
        
        return response, token_count
    
    async def _select_best_response(
        self, 
        query: str, 
        results: List[PipelineResult]
    ) -> tuple[str, int]:
        """Use LLM to select the best response from the options"""
        
        responses_text = "\n\n".join([
            f"[Option {i+1} - {r.pipeline_name}]\n{r.response}"
            for i, r in enumerate(results)
        ])
        
        selection_prompt = f"""Given the question and multiple candidate answers below, select the BEST answer.

Question: {query}

{responses_text}

Which option provides the most accurate and complete answer? 
Reply with ONLY the text of the best answer, nothing else."""
        
        llm_service = LLMService()
        response, token_count = await llm_service.generate_response(
            query="Select the best answer",
            context=selection_prompt,
            system_prompt="You are an expert at evaluating answer quality. Select the most accurate and complete answer."
        )
        
        return response, token_count
    
    def _vote_on_responses(self, results: List[PipelineResult]) -> tuple[str, int]:
        """Simple voting: return the longest/most detailed response"""
        
        # Simple heuristic: longer responses are often more detailed
        best_result = max(results, key=lambda r: len(r.response))
        return best_result.response, best_result.token_count
    
    def get_custom_pipelines(self, session_id: str) -> List[Dict[str, Any]]:
        """Get all custom pipelines for a session"""

        if session_id not in self._custom_pipelines:
            return []
        
        return [
            {
                "name": config.name,
                "source_pipelines": config.source_pipelines,
                "fusion_strategy": config.fusion_strategy,
                "description": config.description
            }
            for config in self._custom_pipelines[session_id].values()
        ]

    async def _run_pipelines(
        self,
        session_id: str,
        query: str,
        pipeline_names: List[str]
    ) -> List[PipelineResult]:
        """Run a set of pipelines with one shared retrieval pass per embedding profile."""
        if not pipeline_names:
            return []

        shared_store_key = self._shared_store_keys.get(session_id, f"{session_id}_shared")
        shared_candidates = await self._prepare_shared_candidates(
            query=query,
            pipeline_names=pipeline_names,
            shared_store_key=shared_store_key
        )
        semaphore = asyncio.Semaphore(self.pipeline_concurrency)

        async def run_single_pipeline(name: str) -> Optional[PipelineResult]:
            pipeline = self.pipelines[name]
            try:
                async with semaphore:
                    print(f"Running {name}...")
                    result = await pipeline.query(
                        session_id=session_id,
                        query=query,
                        shared_store_key=shared_store_key,
                        precomputed_retrieved=shared_candidates.get(name)
                    )
                    print(f"Completed {name}")
                    return result
            except Exception as e:
                print(f"Pipeline {name} error: {e}")
                return None

        results = await asyncio.gather(*(run_single_pipeline(name) for name in pipeline_names))
        return [result for result in results if result is not None]

    async def _prepare_shared_candidates(
        self,
        query: str,
        pipeline_names: List[str],
        shared_store_key: str
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Retrieve once per embedding profile and fan out candidates to matching pipelines."""
        grouped_pipelines: Dict[tuple[str, str], Dict[str, Any]] = {}

        for name in pipeline_names:
            pipeline = self.pipelines[name]
            group_key = (pipeline.config.embedding_model, shared_store_key)

            if group_key not in grouped_pipelines:
                grouped_pipelines[group_key] = {
                    "pipeline": pipeline,
                    "names": [],
                    "search_top_k": 0
                }

            grouped_pipelines[group_key]["names"].append(name)
            grouped_pipelines[group_key]["search_top_k"] = max(
                grouped_pipelines[group_key]["search_top_k"],
                pipeline.config.top_k * 2
            )

        shared_candidates: Dict[str, List[Dict[str, Any]]] = {}

        async def prepare_group(group: Dict[str, Any]) -> None:
            pipeline = group["pipeline"]
            search_top_k = group["search_top_k"]

            query_embedding = await pipeline.embedding_service.embed_query(query)
            retrieved = await pipeline.vector_store.search(
                store_key=shared_store_key,
                query_vector=query_embedding,
                top_k=search_top_k,
                threshold=0.01
            )

            print(
                f"Prepared {len(retrieved)} shared candidates for {', '.join(group['names'])}"
            )

            for pipeline_name in group["names"]:
                shared_candidates[pipeline_name] = retrieved

        await asyncio.gather(*(prepare_group(group) for group in grouped_pipelines.values()))
        return shared_candidates
