"""
Vector Store Service
Qdrant-based persistent vector storage with similarity search
Uses local file-based persistence (no external server required)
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
    Filter,
    FieldCondition,
    MatchValue
)


# Global singleton client to avoid lock conflicts
_global_qdrant_client: Optional[QdrantClient] = None
_global_lock = asyncio.Lock()


def _get_global_client(persist_directory: str) -> QdrantClient:
    """Get or create the global singleton Qdrant client"""
    global _global_qdrant_client
    
    if _global_qdrant_client is None:
        # Ensure directory exists
        os.makedirs(persist_directory, exist_ok=True)
        
        # Use local file-based storage (no server needed)
        _global_qdrant_client = QdrantClient(path=persist_directory)
        print(f"[Qdrant] Initialized persistent store at {persist_directory}")
    
    return _global_qdrant_client


class VectorStore:
    """Qdrant-based persistent vector store with local file storage"""
    
    def __init__(self, persist_directory: str = None):
        self.persist_directory = persist_directory or os.getenv("QDRANT_PERSIST_DIR", "./data/qdrant_db")
        self._collection_dimensions: Dict[str, int] = {}
        self._known_collections = set()
    
    def _get_client(self) -> QdrantClient:
        """Get the global singleton Qdrant client"""
        return _get_global_client(self.persist_directory)
    
    def _sanitize_collection_name(self, name: str) -> str:
        """Sanitize collection name for Qdrant"""
        # Replace invalid characters
        sanitized = name.replace(":", "_").replace("/", "_").replace(" ", "_").replace("-", "_")
        # Ensure it starts with a letter
        if sanitized and not sanitized[0].isalpha():
            sanitized = f"col_{sanitized}"
        return sanitized.lower()
    
    async def add_vectors(
        self,
        store_key: str,
        vectors: List[List[float]],
        documents: List[Dict[str, Any]]
    ) -> None:
        """Add vectors and documents to Qdrant collection"""
        
        if not vectors or not documents:
            return
        
        async with _global_lock:
            client = self._get_client()
            collection_name = self._sanitize_collection_name(store_key)
            vector_dim = len(vectors[0])
            
            # Check if collection exists, create if not
            collection_names = await self._get_collection_names(client, refresh=True)
            
            if collection_name not in collection_names:
                await asyncio.to_thread(
                    client.create_collection,
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=vector_dim,
                        distance=Distance.COSINE
                    )
                )
                print(f"[Qdrant] Created collection '{collection_name}' with {vector_dim} dimensions")
                self._known_collections.add(collection_name)
            
            self._collection_dimensions[collection_name] = vector_dim
            
            # Prepare points for Qdrant
            points = []
            for i, (vector, doc) in enumerate(zip(vectors, documents)):
                # Generate unique ID
                point_id = str(uuid.uuid4())
                
                # Build payload with document metadata
                payload = {
                    "content": doc.get("content", ""),
                    "doc_id": doc.get("doc_id", ""),
                    "chunk_id": doc.get("chunk_id", f"chunk_{i}"),
                    "filename": doc.get("filename", ""),
                    "chunk_index": doc.get("chunk_index", i),
                    "source": doc.get("source", "")
                }
                
                points.append(PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                ))
            
            # Upsert points
            await asyncio.to_thread(
                client.upsert,
                collection_name=collection_name,
                points=points
            )
            
            print(f"[Qdrant] Added {len(points)} vectors to collection '{collection_name}'")
    
    async def search(
        self,
        store_key: str,
        query_vector: List[float],
        top_k: int = 5,
        threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors using Qdrant"""
        
        client = self._get_client()
        collection_name = self._sanitize_collection_name(store_key)
        
        # Check if collection exists
        collection_names = await self._get_collection_names(client)
        
        if collection_name not in collection_names:
            print(f"[Qdrant] Collection '{collection_name}' not found")
            return []
        
        # Search in Qdrant using query_points (new API in qdrant-client 1.7+)
        try:
            results = await asyncio.to_thread(
                client.query_points,
                collection_name=collection_name,
                query=query_vector,
                limit=top_k,
                score_threshold=threshold if threshold > 0 else None
            )
            # Extract points from QueryResponse
            points = results.points if hasattr(results, 'points') else []
        except Exception as e:
            print(f"[Qdrant] Search error: {e}")
            return []
        
        # Convert to our format
        output = []
        for hit in points:
            output.append({
                "document": {
                    "content": hit.payload.get("content", ""),
                    "metadata": {
                        "doc_id": hit.payload.get("doc_id", ""),
                        "filename": hit.payload.get("filename", ""),
                        "chunk_index": hit.payload.get("chunk_index", 0)
                    }
                },
                "content": hit.payload.get("content", ""),
                "score": float(hit.score),
                "doc_id": hit.payload.get("chunk_id", str(hit.id))
            })
        
        return output
    
    async def delete_store(self, store_key: str) -> None:
        """Delete a Qdrant collection"""
        
        async with _global_lock:
            client = self._get_client()
            collection_name = self._sanitize_collection_name(store_key)
            
            try:
                await asyncio.to_thread(client.delete_collection, collection_name=collection_name)
                if collection_name in self._collection_dimensions:
                    del self._collection_dimensions[collection_name]
                self._known_collections.discard(collection_name)
                print(f"[Qdrant] Deleted collection '{collection_name}'")
            except Exception as e:
                print(f"[Qdrant] Could not delete collection '{collection_name}': {e}")
    
    async def get_store_stats(self, store_key: str) -> Dict[str, Any]:
        """Get statistics about a collection"""
        
        client = self._get_client()
        collection_name = self._sanitize_collection_name(store_key)
        
        try:
            info = await asyncio.to_thread(client.get_collection, collection_name=collection_name)
            return {
                "exists": True,
                "num_vectors": info.points_count,
                "collection_name": collection_name,
                "vector_size": info.config.params.vectors.size
            }
        except Exception:
            return {"exists": False}
    
    async def list_stores(self) -> List[str]:
        """List all collections"""
        client = self._get_client()
        return await self._get_collection_names(client, refresh=True)
    
    async def collection_exists(self, store_key: str) -> bool:
        """Check if a collection exists"""
        client = self._get_client()
        collection_name = self._sanitize_collection_name(store_key)
        
        collection_names = await self._get_collection_names(client)
        return collection_name in collection_names

    async def _get_collection_names(self, client: QdrantClient, refresh: bool = False) -> List[str]:
        """Fetch collection names once and keep a local cache."""
        if not refresh and self._known_collections:
            return list(self._known_collections)

        collections = await asyncio.to_thread(lambda: client.get_collections().collections)
        self._known_collections = {c.name for c in collections}
        return list(self._known_collections)
