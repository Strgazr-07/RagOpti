"""
Embedding Service
Handles text embedding generation using different models including Google Gemini
"""

import os
from typing import List, Optional
import numpy as np
from abc import ABC, abstractmethod
import httpx
import asyncio


class BaseEmbedder(ABC):
    """Abstract base class for embedding models"""
    
    @abstractmethod
    async def embed(self, texts: List[str]) -> List[List[float]]:
        pass
    
    @abstractmethod
    async def embed_query(self, query: str) -> List[float]:
        pass


class GeminiEmbedder(BaseEmbedder):
    """Google Gemini embedding model with rate limiting"""
    
    def __init__(self, model: str = "gemini-embedding-001"):
        self.model = "gemini-embedding-001"  # Gemini embedding model
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self.dimensions = 3072
        self.requests_per_minute = 14  # Stay under 15 RPM limit
        self.min_delay = 60.0 / self.requests_per_minute  # ~4.3 seconds between requests
    
    async def embed(self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        """Embed multiple texts with rate limiting and retry logic"""
        
        if not self.api_key:
            # Return mock embeddings for demo
            return [self._mock_embedding() for _ in texts]
        
        embeddings = []
        total = len(texts)
        
        print(f"Embedding {total} texts (rate limited to {self.requests_per_minute} req/min)...")
        
        async with httpx.AsyncClient() as client:
            for i, text in enumerate(texts):
                embedding = await self._embed_with_retry(client, text, task_type, i, total)
                embeddings.append(embedding)
                
                # Rate limiting delay (except for last item)
                if i < total - 1:
                    await asyncio.sleep(self.min_delay)
        
        print(f"Completed embedding {total} texts")
        return embeddings
    
    async def _embed_with_retry(
        self, 
        client: httpx.AsyncClient, 
        text: str, 
        task_type: str,
        index: int,
        total: int,
        max_retries: int = 3
    ) -> List[float]:
        """Embed a single text with retry logic for rate limits"""
        
        truncated_text = text[:2048] if len(text) > 2048 else text
        
        for attempt in range(max_retries):
            try:
                response = await client.post(
                    f"{self.base_url}/{self.model}:embedContent?key={self.api_key}",
                    headers={
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": f"models/{self.model}",
                        "content": {
                            "parts": [
                                {"text": truncated_text}
                            ]
                        },
                        "taskType": task_type
                    },
                    timeout=30.0
                )
                
                if response.status_code == 429:
                    # Rate limited - wait and retry
                    wait_time = (attempt + 1) * 10  # 10s, 20s, 30s
                    print(f"Rate limited, waiting {wait_time}s before retry...")
                    await asyncio.sleep(wait_time)
                    continue
                
                response.raise_for_status()
                data = response.json()
                
                embedding = data["embedding"]["values"]
                if (index + 1) % 5 == 0 or index == total - 1:
                    print(f"  Embedded {index + 1}/{total} chunks")
                return embedding
                
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5
                    print(f"Embedding error (attempt {attempt + 1}), retrying in {wait_time}s: {e}")
                    await asyncio.sleep(wait_time)
                else:
                    print(f"Embedding failed after {max_retries} attempts: {e}")
                    return self._mock_embedding()
        
        return self._mock_embedding()
    
    async def embed_query(self, query: str) -> List[float]:
        """Embed a single query with RETRIEVAL_QUERY task type"""
        # For queries, we can do a direct call without rate limiting delays
        if not self.api_key:
            return self._mock_embedding()
        
        async with httpx.AsyncClient() as client:
            return await self._embed_with_retry(client, query, "RETRIEVAL_QUERY", 0, 1)
    
    def _mock_embedding(self) -> List[float]:
        """Generate mock embedding for demo purposes"""
        return list(np.random.randn(self.dimensions).astype(float))


class CohereEmbedder(BaseEmbedder):
    """Cohere embedding model using v2 API with rate limit handling"""
    
    def __init__(self, model: str = "embed-english-v3.0"):
        self.model = "embed-english-v3.0"
        self.api_key = os.getenv("COHERE_API_KEY", "")
        self.base_url = "https://api.cohere.com/v2/embed"
        self.dimensions = 1024
        self.batch_size = 48  # Reduced batch size for rate limit safety
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts with batching and rate limit handling"""
        
        if not self.api_key:
            return [self._mock_embedding() for _ in texts]
        
        all_embeddings = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        
        # Process in batches with proper delays
        for batch_num, i in enumerate(range(0, len(texts), self.batch_size)):
            batch = texts[i:i + self.batch_size]
            batch_embeddings = await self._embed_batch_with_retry(batch, batch_num + 1, total_batches)
            all_embeddings.extend(batch_embeddings)
            
            # Delay between batches to respect rate limits (2 seconds)
            if i + self.batch_size < len(texts):
                await asyncio.sleep(2.0)
        
        return all_embeddings
    
    async def _embed_batch_with_retry(self, texts: List[str], batch_num: int, total_batches: int, max_retries: int = 5) -> List[List[float]]:
        """Embed a single batch of texts with retry logic for rate limits"""
        
        for attempt in range(max_retries):
            async with httpx.AsyncClient() as client:
                try:
                    response = await client.post(
                        self.base_url,
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json"
                        },
                        json={
                            "texts": texts,
                            "model": self.model,
                            "input_type": "search_document",
                            "embedding_types": ["float"]
                        },
                        timeout=60.0
                    )
                    
                    if response.status_code == 429:
                        # Rate limited - exponential backoff
                        wait_time = (attempt + 1) * 5  # 5s, 10s, 15s, 20s, 25s
                        print(f"  Rate limited on batch {batch_num}/{total_batches}, waiting {wait_time}s...")
                        await asyncio.sleep(wait_time)
                        continue
                    
                    response.raise_for_status()
                    data = response.json()
                    
                    print(f"  Embedded batch {batch_num}/{total_batches} ({len(texts)} texts)")
                    return data["embeddings"]["float"]
                    
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 429 and attempt < max_retries - 1:
                        wait_time = (attempt + 1) * 5
                        print(f"  Rate limited, waiting {wait_time}s before retry...")
                        await asyncio.sleep(wait_time)
                        continue
                    print(f"Cohere embedding error: {e}")
                    return [self._mock_embedding() for _ in texts]
                except Exception as e:
                    print(f"Cohere embedding error: {e}")
                    return [self._mock_embedding() for _ in texts]
        
        print(f"Failed batch {batch_num} after {max_retries} retries")
        return [self._mock_embedding() for _ in texts]
    
    async def embed_query(self, query: str) -> List[float]:
        """Embed a single query"""
        
        if not self.api_key:
            return self._mock_embedding()
        
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "texts": [query],
                        "model": self.model,
                        "input_type": "search_query",
                        "embedding_types": ["float"]
                    },
                    timeout=60.0
                )
                response.raise_for_status()
                data = response.json()
                
                # v2 API returns embeddings under embeddings.float
                return data["embeddings"]["float"][0]
            except Exception as e:
                print(f"Cohere embedding error: {e}")
                return self._mock_embedding()
    
    def _mock_embedding(self) -> List[float]:
        """Generate mock embedding for demo purposes"""
        return list(np.random.randn(self.dimensions).astype(float))


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local sentence-transformers embedding model"""
    
    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        default_model = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")
        self.model_name = default_model if model in {"sentence-transformers", "sentence_transformers"} else model
        self.dimensions = 384
        self._model = None
    
    def _load_model(self):
        """Lazy load the model"""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                print("sentence-transformers not installed, using mock embeddings")
                self._model = None
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts"""
        self._load_model()
        
        if self._model is None:
            return [self._mock_embedding() for _ in texts]
        
        # Run in thread pool to not block async
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self._model.encode(texts).tolist()
        )
        return embeddings
    
    async def embed_query(self, query: str) -> List[float]:
        """Embed a single query"""
        embeddings = await self.embed([query])
        return embeddings[0]
    
    def _mock_embedding(self) -> List[float]:
        """Generate mock embedding for demo purposes"""
        return list(np.random.randn(self.dimensions).astype(float))


class EmbeddingService:
    """Unified embedding service that supports multiple backends"""
    
    EMBEDDER_MAP = {
        "gemini-embedding": GeminiEmbedder,
        "text-embedding-004": GeminiEmbedder,
        "text-embedding-3-small": GeminiEmbedder,  # Map OpenAI models to Gemini
        "text-embedding-3-large": GeminiEmbedder,  # Map OpenAI models to Gemini
        "cohere-embed-v3": CohereEmbedder,
        "sentence-transformers": SentenceTransformerEmbedder,
    }
    
    def __init__(self, model: str = "gemini-embedding"):
        self.model = model
        if model.startswith("sentence-transformers:"):
            self.embedder = SentenceTransformerEmbedder(model.split(":", 1)[1])
            return

        embedder_class = self.EMBEDDER_MAP.get(model, GeminiEmbedder)
        self.embedder = embedder_class(model)
    
    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts for document storage"""
        # Use RETRIEVAL_DOCUMENT task type for documents
        if hasattr(self.embedder, 'embed') and 'task_type' in self.embedder.embed.__code__.co_varnames:
            return await self.embedder.embed(texts, task_type="RETRIEVAL_DOCUMENT")
        return await self.embedder.embed(texts)
    
    async def embed_query(self, query: str) -> List[float]:
        """Embed a single query for retrieval"""
        return await self.embedder.embed_query(query)
