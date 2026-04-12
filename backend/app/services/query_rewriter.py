"""
Query rewriter with fast heuristic defaults and optional Ollama rewrites.
"""

import os
import re
from typing import List

from app.services.logging_config import get_logger
from app.services.ollama_client import OllamaClient

logger = get_logger(__name__)


class QueryRewriter:
    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what",
        "when", "where", "which", "who", "why", "with", "your",
    }

    def __init__(self):
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("OLLAMA_REWRITE_MODEL", "qwen2.5:1.5b")
        self.hyde_count = int(os.getenv("HYDE_NUM_HYPOTHETICAL", "1"))
        self.multi_query_count = int(os.getenv("MULTI_QUERY_VARIANTS", "2"))
        self.use_llm_rewrites = os.getenv("RAG_ENABLE_LLM_QUERY_REWRITES", "false").lower() == "true"
        self.ollama_client = OllamaClient(self.base_url)
        self.fallback_models = [os.getenv("OLLAMA_MODEL"), "qwen2.5:1.5b"]

    async def generate_hypothetical_documents(self, query: str) -> List[str]:
        if not self.use_llm_rewrites:
            docs = self._fallback_hyde_documents(query)
            logger.info("HyDE: heuristic rewrite for '%s...'", query[:40])
            return docs[: self.hyde_count]

        prompt = (
            "Write a short factual paragraph (2-3 sentences) that would directly answer "
            "this question if found in a textbook. Output ONLY the paragraph.\n\n"
            f"Question: {query}\n\nParagraph:"
        )
        raw = await self._call_ollama(prompt, max_tokens=96)
        if not raw.strip():
            return self._fallback_hyde_documents(query)

        docs = [doc.strip() for doc in raw.split("---") if doc.strip()]
        logger.info("HyDE: %d doc(s) for '%s...'", len(docs), query[:40])
        return docs[: self.hyde_count] if docs else self._fallback_hyde_documents(query)

    async def generate_query_variants(self, query: str) -> List[str]:
        if not self.use_llm_rewrites:
            variants = self._fallback_query_variants(query)
            logger.info("Multi-query: heuristic %d variants for '%s...'", len(variants), query[:40])
            return variants[: self.multi_query_count + 1]

        prompt = (
            f"Rewrite this question {self.multi_query_count} different ways to improve search recall. "
            "Output ONLY the rewritten questions, one per line.\n\n"
            f"Original: {query}\n\nRewritten:"
        )
        raw = await self._call_ollama(prompt, max_tokens=80)
        variants = [line.strip() for line in raw.splitlines() if line.strip() and len(line.strip()) > 10]

        seen = set()
        unique: List[str] = []
        for variant in variants + self._fallback_query_variants(query):
            key = variant.lower()
            if key not in seen:
                seen.add(key)
                unique.append(variant)

        logger.info("Multi-query: %d variants for '%s...'", len(unique), query[:40])
        return unique[: self.multi_query_count + 1]

    async def _call_ollama(self, prompt: str, max_tokens: int = 96) -> str:
        try:
            data = await self.ollama_client.generate_with_fallback(
                payload={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {
                        "temperature": 0.3,
                        "num_predict": max_tokens,
                        "num_ctx": 2048,
                    },
                },
                timeout=25.0,
                fallback_models=self.fallback_models,
            )
            resolved_model = data.get("_resolved_model")
            if resolved_model and resolved_model != self.model:
                logger.warning("QueryRewriter fallback model selected: %s -> %s", self.model, resolved_model)
                self.model = resolved_model
            return data.get("response", "")
        except Exception as exc:
            logger.error("QueryRewriter error: %s", exc)
            return ""

    def _fallback_hyde_documents(self, query: str) -> List[str]:
        cleaned = self._clean_query(query)
        keywords = self._keywords(cleaned)
        keyword_text = ", ".join(keywords[:6]) if keywords else cleaned
        return [
            (
                f"This document answers the question '{cleaned}'. "
                f"It focuses on {keyword_text}. "
                "It explains the main concepts, supporting facts, and relevant details needed for an accurate answer."
            )
        ]

    def _fallback_query_variants(self, query: str) -> List[str]:
        cleaned = self._clean_query(query)
        keywords = self._keywords(cleaned)

        variants = [cleaned]
        if keywords:
            variants.append(" ".join(keywords[: min(6, len(keywords))]))

        stripped = re.sub(r"^(what|how|why|when|where|which|who)\s+", "", cleaned, flags=re.IGNORECASE)
        if stripped and stripped.lower() != cleaned.lower():
            variants.append(f"Explain {stripped}")
        else:
            variants.append(f"Detailed information about {cleaned}")

        unique: List[str] = []
        seen = set()
        for variant in variants:
            key = variant.lower()
            if variant and key not in seen:
                seen.add(key)
                unique.append(variant)
        return unique

    @staticmethod
    def _clean_query(query: str) -> str:
        return re.sub(r"\s+", " ", query.strip()).rstrip("?")

    def _keywords(self, text: str) -> List[str]:
        tokens = re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
        ordered: List[str] = []
        seen = set()
        for token in tokens:
            if token in self.STOPWORDS or token in seen:
                continue
            seen.add(token)
            ordered.append(token)
        return ordered
