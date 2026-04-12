"""
LLM Service
Local response generation and reranking via Ollama + FlashRank.
No external API calls — runs entirely on-device.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

from flashrank import Ranker, RerankRequest  # type: ignore

from app.services.logging_config import get_logger
from app.services.ollama_client import OllamaClient

logger = get_logger(__name__)


class LLMService:
    """Generate answers with local Ollama and rerank with FlashRank."""

    _shared_ranker: Optional[Ranker] = None
    _ranker_init_attempted = False

    def __init__(self, model: str = None):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.max_tokens = max(48, int(os.getenv("OLLAMA_GENERATE_MAX_TOKENS", "96")))
        self.max_context = max(1024, int(os.getenv("OLLAMA_GENERATE_CONTEXT", "3072")))
        self.fallback_models = [
            os.getenv("OLLAMA_FALLBACK_MODEL"),
            os.getenv("OLLAMA_REWRITE_MODEL"),
            "qwen2.5:1.5b",
        ]
        self.ollama_client = OllamaClient(self.base_url)

        logger.info("LLMService: model=%s", self.model)
        self.ranker = self._get_shared_ranker()

    @classmethod
    def _get_shared_ranker(cls) -> Optional[Ranker]:
        if cls._shared_ranker is not None:
            return cls._shared_ranker
        if cls._ranker_init_attempted:
            return None

        cls._ranker_init_attempted = True
        try:
            cls._shared_ranker = Ranker()
            logger.info("FlashRank ranker initialised")
        except Exception as exc:
            logger.warning("FlashRank init failed (%s); reranking will use score-sort fallback", exc)
            cls._shared_ranker = None
        return cls._shared_ranker

    # ------------------------------------------------------------------ #
    #  Generation                                                          #
    # ------------------------------------------------------------------ #

    async def generate_response(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None,
    ) -> Tuple[str, int]:
        if system_prompt is None:
            system_prompt = (
                "You are a precise, helpful assistant. "
                "Answer the user's question using ONLY the provided context. "
                "Be concise: use a short paragraph or up to 5 brief bullet points. "
                "If the answer is not in the context, say so explicitly."
            )

        user_prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"

        try:
            data = await self.ollama_client.generate_with_fallback(
                payload={
                    "model": self.model,
                    "prompt": f"{system_prompt}\n\n{user_prompt}",
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {
                        "temperature": 0.1,
                        "num_predict": self.max_tokens,
                        "num_ctx": self.max_context,
                    },
                },
                timeout=60.0,
                fallback_models=self.fallback_models,
            )
            resolved_model = data.get("_resolved_model")
            if resolved_model and resolved_model != self.model:
                logger.warning("LLMService fallback model selected: %s -> %s", self.model, resolved_model)
                self.model = resolved_model
            return data.get("response", ""), data.get("eval_count", 0)
        except Exception as exc:
            logger.error("LLM generation error: %s", exc)
            return (
                "I encountered an error generating the response. "
                "Ensure Ollama is running and the model is pulled.",
                0,
            )

    # ------------------------------------------------------------------ #
    #  Reranking (FlashRank cross-encoder)                                #
    # ------------------------------------------------------------------ #

    async def rerank_documents(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Rerank documents using FlashRank's TinyBERT cross-encoder."""
        if not documents:
            return []

        if not self.ranker:
            return self._score_sort_fallback(documents, top_k)

        try:
            passages = [
                {
                    "id": i,
                    "text": doc.get("content", doc.get("document", {}).get("content", ""))[:1000],
                    "meta": {"idx": i},
                }
                for i, doc in enumerate(documents)
            ]

            req = RerankRequest(query=query, passages=passages)
            ranked = self.ranker.rerank(req)

            out: List[Dict[str, Any]] = []
            for item in ranked[:top_k]:
                orig = documents[item["meta"]["idx"]].copy()
                orig["rerank_score"] = float(item["score"])
                out.append(orig)

            logger.info("FlashRank: %d → top %d", len(documents), len(out))
            return out

        except Exception as exc:
            logger.error("FlashRank error: %s", exc)
            return self._score_sort_fallback(documents, top_k)

    @staticmethod
    def _score_sort_fallback(
        documents: List[Dict[str, Any]], top_k: int
    ) -> List[Dict[str, Any]]:
        docs = sorted(documents, key=lambda d: d.get("score", 0), reverse=True)
        for i, d in enumerate(docs):
            d["rerank_score"] = 1.0 - i * 0.05
        return docs[:top_k]
