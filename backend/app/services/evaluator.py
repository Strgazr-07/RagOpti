"""
Fast pipeline evaluator.

Default mode uses local heuristics so query latency stays low.
Optional Ollama judging can be enabled with RAG_ENABLE_LLM_EVALUATION=true.
"""

import asyncio
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set

from app.services.logging_config import get_logger
from app.services.ollama_client import OllamaClient
from app.services.rag_pipelines import PipelineResult

logger = get_logger(__name__)


class PipelineEvaluator:
    SCORE_KEYS = [
        "accuracy",
        "relevance",
        "completeness",
        "coherence",
        "groundedness",
        "faithfulness",
    ]
    OVERALL_WEIGHTS = {
        "accuracy": 0.24,
        "relevance": 0.19,
        "completeness": 0.12,
        "coherence": 0.10,
        "groundedness": 0.18,
        "faithfulness": 0.17,
    }
    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
        "what", "when", "where", "which", "who", "why", "with", "you", "your",
    }

    def __init__(self):
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("OLLAMA_EVAL_MODEL", "qwen2.5:1.5b")
        self.use_llm_evaluation = os.getenv("RAG_ENABLE_LLM_EVALUATION", "false").lower() == "true"
        self.ollama_client = OllamaClient(self.base_url)
        self.fallback_models = [os.getenv("OLLAMA_MODEL"), "qwen2.5:1.5b"]
        logger.info(
            "Evaluator using %s mode with model: %s",
            "llm+heuristic" if self.use_llm_evaluation else "heuristic",
            self.model,
        )

    async def evaluate_all(
        self, query: str, pipeline_results: List[PipelineResult]
    ) -> List[Dict[str, Any]]:
        if not pipeline_results:
            return []

        if not self.use_llm_evaluation:
            return [self._format_evaluation(result, self._compute_heuristic_scores(query, result))
                    for result in pipeline_results]

        tasks = [self._evaluate_one(query, result) for result in pipeline_results]
        return list(await asyncio.gather(*tasks))

    async def _evaluate_one(
        self, query: str, result: PipelineResult
    ) -> Dict[str, Any]:
        heuristic_scores = self._compute_heuristic_scores(query, result)
        llm_scores = await self._judge_with_ollama(query, result)
        blended = self._blend_scores(llm_scores=llm_scores, heuristic_scores=heuristic_scores)
        return self._format_evaluation(result, blended)

    def _format_evaluation(
        self, result: PipelineResult, scores: Dict[str, float]
    ) -> Dict[str, Any]:
        return {
            "pipeline_name": result.pipeline_name,
            "strategy": {
                "chunk_size": result.config.chunk_size,
                "chunk_overlap": result.config.chunk_overlap,
                "embedding_model": result.config.embedding_model,
                "reranking_enabled": result.config.reranking_enabled,
                "top_k": result.config.top_k,
                "description": result.config.description,
                "retrieval_strategy": getattr(result.config, "retrieval_strategy", "dense"),
            },
            "response": result.response,
            "scores": scores,
            "latency_ms": result.latency_ms,
            "cost_estimate": result.cost_estimate,
            "retrieved_chunks": len(result.retrieved_chunks),
            "token_count": result.token_count,
        }

    def _compute_heuristic_scores(
        self, query: str, result: PipelineResult
    ) -> Dict[str, float]:
        answer = result.response or ""
        context = " ".join(chunk.get("content", "") for chunk in result.retrieved_chunks[:4])

        if not answer.strip():
            return self._fallback_scores()

        answer_lower = answer.lower()
        generated_error = "encountered an error generating the response" in answer_lower

        query_terms = self._keywords(query)
        answer_terms = self._keywords(answer)
        context_terms = self._keywords(context)

        query_coverage = self._overlap_ratio(query_terms, answer_terms)
        context_coverage = self._overlap_ratio(answer_terms, context_terms)
        answer_support = self._support_ratio(answer, context_terms)

        sentence_count = max(1, len(re.findall(r"[.!?]+", answer)))
        answer_length = len(answer.split())
        completeness = min(1.0, max(0.2, answer_length / 70.0))
        if answer_length < 10:
            completeness *= 0.55

        unsupported_penalty = 0.18 if answer_terms and context_terms and context_coverage < 0.25 else 0.0
        missing_answer_penalty = 0.25 if "not in the context" in answer_lower and context.strip() else 0.0
        error_penalty = 0.45 if generated_error else 0.0

        scores = {
            "accuracy": self._clamp((0.60 * answer_support) + (0.40 * context_coverage)
                                    - unsupported_penalty - missing_answer_penalty - error_penalty),
            "relevance": self._clamp((0.72 * query_coverage) + (0.28 * min(1.0, answer_length / 55.0))
                                     - (0.20 if generated_error else 0.0)),
            "completeness": self._clamp(completeness * (0.60 + (0.40 * query_coverage))
                                        - (0.15 if generated_error else 0.0)),
            "coherence": self._clamp(0.55 + min(0.30, sentence_count * 0.07)
                                     - (0.12 if answer_length < 8 else 0.0)
                                     - (0.18 if generated_error else 0.0)),
            "groundedness": self._clamp((0.68 * context_coverage) + (0.32 * answer_support)
                                        - unsupported_penalty - error_penalty),
            "faithfulness": self._clamp((0.74 * answer_support) + (0.26 * context_coverage)
                                        - (unsupported_penalty * 1.2) - error_penalty),
        }
        scores["overall"] = self._compute_weighted_overall(scores)
        return scores

    async def _judge_with_ollama(
        self, query: str, result: PipelineResult
    ) -> Dict[str, float]:
        context = "\n".join(chunk.get("content", "")[:220] for chunk in result.retrieved_chunks[:3])
        prompt = f"""Evaluate this retrieval-augmented answer.
Use the provided context as the evidence source.
Return ONLY valid JSON.

Question: {query[:140]}
Context: {context[:520]}
Answer: {result.response[:360]}

Required JSON:
{{"accuracy": <0-100>, "relevance": <0-100>, "completeness": <0-100>, "coherence": <0-100>, "groundedness": <0-100>, "faithfulness": <0-100>}}
"""
        try:
            data = await self.ollama_client.generate_with_fallback(
                payload={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {
                        "temperature": 0,
                        "num_predict": 80,
                        "num_ctx": 2048,
                    },
                },
                timeout=20.0,
                fallback_models=self.fallback_models,
            )
            resolved_model = data.get("_resolved_model")
            if resolved_model and resolved_model != self.model:
                logger.warning("Evaluator fallback model selected: %s -> %s", self.model, resolved_model)
                self.model = resolved_model
            parsed = self._extract_json_object(data.get("response", ""))
            if not isinstance(parsed, dict):
                return self._fallback_scores()
            return self._normalize_scores(parsed)
        except Exception as exc:
            logger.warning("Evaluator LLM fallback to heuristics: %s", exc)
            return self._fallback_scores()

    def _blend_scores(
        self,
        llm_scores: Dict[str, float],
        heuristic_scores: Dict[str, float],
    ) -> Dict[str, float]:
        blended = {}
        for key in self.SCORE_KEYS:
            llm_value = llm_scores.get(key, 0.75)
            heuristic_value = heuristic_scores.get(key, 0.75)
            weight = 0.55 if key in {"accuracy", "groundedness", "faithfulness"} else 0.50
            blended[key] = self._clamp((weight * llm_value) + ((1 - weight) * heuristic_value))
        blended["overall"] = self._compute_weighted_overall(blended)
        return blended

    def generate_recommendation(
        self, evaluations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not evaluations:
            return {"message": "No evaluations available"}

        best_overall = max(
            evaluations,
            key=lambda item: (
                item["scores"]["overall"],
                item["scores"]["accuracy"],
                item["scores"]["faithfulness"],
                -item["latency_ms"],
            ),
        )
        best_accuracy = max(evaluations, key=lambda item: item["scores"]["accuracy"])
        best_relevance = max(evaluations, key=lambda item: item["scores"]["relevance"])
        best_faithfulness = max(evaluations, key=lambda item: item["scores"]["faithfulness"])
        fastest = min(evaluations, key=lambda item: item["latency_ms"])

        baseline = evaluations[0]
        base_acc = baseline["scores"]["accuracy"]
        best_acc = best_accuracy["scores"]["accuracy"]
        acc_improvement = ((best_acc - base_acc) / base_acc * 100) if base_acc > 0 else 0
        base_lat = baseline["latency_ms"]
        speed_improvement = ((base_lat - fastest["latency_ms"]) / base_lat * 100) if base_lat > 0 else 0

        return {
            "best_overall": {
                "pipeline": best_overall["pipeline_name"],
                "score": best_overall["scores"]["overall"],
                "strategy": best_overall["strategy"],
            },
            "best_accuracy": {
                "pipeline": best_accuracy["pipeline_name"],
                "score": best_accuracy["scores"]["accuracy"],
            },
            "best_relevance": {
                "pipeline": best_relevance["pipeline_name"],
                "score": best_relevance["scores"]["relevance"],
            },
            "best_faithfulness": {
                "pipeline": best_faithfulness["pipeline_name"],
                "score": best_faithfulness["scores"]["faithfulness"],
            },
            "fastest": {
                "pipeline": fastest["pipeline_name"],
                "latency_ms": fastest["latency_ms"],
            },
            "improvements": {
                "accuracy_improvement_pct": round(acc_improvement, 1),
                "speed_improvement_pct": round(speed_improvement, 1),
            },
            "summary": self._summary(best_overall, acc_improvement),
        }

    def _summary(self, best: Dict[str, Any], acc_improvement: float) -> str:
        parts = [
            f"**{best['pipeline_name']}** performs best overall "
            f"(score: {best['scores']['overall']:.1%})."
        ]
        strategy = best["strategy"]
        if acc_improvement > 5:
            parts.append(
                f"It delivers a **{acc_improvement:.0f}% accuracy improvement** over the baseline pipeline."
            )
        parts.append(
            f"Retrieval strategy: **{strategy.get('retrieval_strategy', 'dense')}**, "
            f"top_k={strategy['top_k']}, "
            f"reranking={'enabled' if strategy['reranking_enabled'] else 'disabled'}."
        )
        return " ".join(parts)

    def _keywords(self, text: str) -> Set[str]:
        return {
            token
            for token in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
            if token not in self.STOPWORDS
        }

    @staticmethod
    def _extract_json_object(content: str) -> Optional[Dict[str, Any]]:
        if not content:
            return None
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            content = match.group()
        content = content.replace("'", '"')
        content = re.sub(r",\s*([}\]])", r"\1", content)
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return None

    def _normalize_scores(self, scores: Dict[str, Any]) -> Dict[str, float]:
        normalized = {}
        for key in self.SCORE_KEYS:
            value = scores.get(key, 75)
            if isinstance(value, (int, float)):
                normalized[key] = self._clamp(value / 100.0)
            else:
                normalized[key] = 0.75
        normalized["overall"] = self._compute_weighted_overall(normalized)
        return normalized

    def _compute_weighted_overall(self, scores: Dict[str, float]) -> float:
        return sum(scores.get(key, 0.0) * weight for key, weight in self.OVERALL_WEIGHTS.items())

    def _overlap_ratio(self, source_terms: Set[str], target_terms: Set[str]) -> float:
        if not source_terms:
            return 0.0
        return len(source_terms & target_terms) / len(source_terms)

    def _support_ratio(self, answer: str, context_terms: Set[str]) -> float:
        answer_terms = [
            token
            for token in re.findall(r"[a-zA-Z0-9]{3,}", answer.lower())
            if token not in self.STOPWORDS
        ]
        if not answer_terms:
            return 0.0

        counts = Counter(answer_terms)
        supported = sum(count for token, count in counts.items() if token in context_terms)
        total = sum(counts.values())
        return supported / total if total else 0.0

    def _fallback_scores(self) -> Dict[str, float]:
        scores = {
            "accuracy": 0.72,
            "relevance": 0.75,
            "completeness": 0.70,
            "coherence": 0.78,
            "groundedness": 0.73,
            "faithfulness": 0.74,
        }
        scores["overall"] = self._compute_weighted_overall(scores)
        return scores

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, value))
