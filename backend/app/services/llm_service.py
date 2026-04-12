"""
LLM Service
Handles LLM interactions for response generation and reranking using local Ollama (Phi-3.5)
No rate limits - runs entirely on local machine
"""

import os
from typing import List, Dict, Any, Tuple, Optional
import httpx
import json
from flashrank import Ranker, RerankRequest


class LLMService:
    """Service for LLM-based operations using local Ollama and FlashRank for reranking"""
    
    def __init__(self, model: str = None):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        
        # Initialize FlashRank (uses a small, fast ONNX model ~40MB)
        # Defaults to ms-marco-TinyBERT-L-2-v2 which is very fast
        print("Initializing FlashRank ranker...")
        try:
            self.ranker = Ranker()
        except Exception as e:
            print(f"Failed to initialize FlashRank: {e}. Reranking will fallback to simple mode.")
            self.ranker = None
    
    async def generate_response(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None
    ) -> Tuple[str, int]:
        """Generate a response using local LLM via Ollama"""
        
        if system_prompt is None:
            system_prompt = """You are a helpful and precise assistant. Answer the user's question based ONLY on the provided context. If the answer is not in the context, say so."""
        
        user_prompt = f"""Context:
{context}

Question: {query}

Answer:"""
        
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": f"{system_prompt}\n\n{user_prompt}",
                        "stream": False,
                        "options": {
                            "temperature": 0.3,
                            "num_predict": 256,
                            "num_ctx": 4096
                        }
                    },
                    timeout=90.0
                )
                response.raise_for_status()
                data = response.json()
                
                content = data.get("response", "")
                token_count = data.get("eval_count", 0)
                
                return content, token_count
            except Exception as e:
                print(f"LLM generation error: {e}")
                return "I apologize, but I encountered an error generating the response.", 0
    
    async def rerank_documents(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Rerank documents using FlashRank (local cross-encoder)"""
        
        if not documents or not self.ranker:
            return documents[:top_k]
            
        try:
            # Prepare passages for FlashRank
            passages = []
            for i, doc in enumerate(documents):
                content = doc.get("content", doc.get("document", {}).get("content", ""))
                passages.append({
                    "id": i,
                    "text": content[:1000],  # Limit text length for reranking
                    "meta": {"original_index": i}
                })
            
            # Perform reranking using the correct API
            rerank_request = RerankRequest(query=query, passages=passages)
            results = self.ranker.rerank(rerank_request)
            
            # Sort and filter original documents
            reranked_docs = []
            for res in results:
                original_idx = res["meta"]["original_index"]
                doc = documents[original_idx].copy()
                doc["rerank_score"] = res["score"]
                reranked_docs.append(doc)
            
            print(f"Reranked {len(documents)} docs -> top {len(reranked_docs[:top_k])}")
            return reranked_docs[:top_k]
            
        except Exception as e:
            print(f"Reranking error: {e}. Returning original order.")
            return documents[:top_k]
    
    def _mock_response(self, query: str) -> str:
        """Generate a mock response when Ollama is not available"""
        return f"""Based on the provided context, I can answer your question about "{query}".

The documents contain relevant information that addresses your query. The key points are:

1. The context provides specific details related to your question.
2. Multiple sources confirm the information presented.
3. The answer is derived directly from the uploaded documents.

Note: This is a demo response. Make sure Ollama is running with 'ollama serve' and pull the model with 'ollama pull phi3.5'."""
    
    def _mock_rerank(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Fallback reranking based on existing similarity scores"""
        docs = documents.copy()
        docs.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        for i, doc in enumerate(docs):
            doc["rerank_position"] = i
            doc["rerank_score"] = 1.0 - (i * 0.1)
        
        return docs
