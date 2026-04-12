"""
Pipeline Evaluator Service
Uses local Ollama plus heuristic signals to evaluate RAG pipeline outputs.
"""

import asyncio
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set

from app.services.ollama_client import OllamaClient
from app.services.rag_pipelines import PipelineResult


class PipelineEvaluator:
    """Evaluates RAG pipeline outputs using local Ollama with heuristic backstops."""

    SCORE_KEYS = ["accuracy", "relevance", "completeness", "coherence", "groundedness"]
    OVERALL_WEIGHTS = {
        "accuracy": 0.30,
        "relevance": 0.25,
        "groundedness": 0.25,
        "completeness": 0.12,
        "coherence": 0.08,
    }
    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
        "what", "when", "where", "which", "who", "why", "with", "you", "your"
    }

    def __init__(self):
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("OLLAMA_EVAL_MODEL") or os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
        self.ollama_client = OllamaClient(self.base_url)
        self.group_eval_enabled = os.getenv("OLLAMA_GROUP_EVAL", "false").lower() == "true"

    async def evaluate_all(
        self,
        query: str,
        pipeline_results: List[PipelineResult]
    ) -> List[Dict[str, Any]]:
        """Evaluate all pipeline results; use grouped judging only when explicitly enabled."""
        if not pipeline_results:
            return []

        grouped_scores = None
        if self.group_eval_enabled and self._can_try_grouped_eval(query, pipeline_results):
            grouped_scores = await self._judge_all_responses(query, pipeline_results)

        if grouped_scores is not None:
            return [
                self._format_evaluation(
                    result=result,
                    scores=self._blend_scores(
                        llm_scores=grouped_scores.get(result.pipeline_name, self._mock_scores()),
                        heuristic_scores=self._compute_heuristic_scores(query, result)
                    )
                )
                for result in pipeline_results
            ]

        tasks = [self._evaluate_single(query, result) for result in pipeline_results]
        evaluations = await asyncio.gather(*tasks)
        return list(evaluations)

    async def _evaluate_single(
        self,
        query: str,
        result: PipelineResult
    ) -> Dict[str, Any]:
        """Default path: smaller per-pipeline judge prompt plus heuristics."""
        context = self._build_context_excerpt(result)
        heuristic_scores = self._compute_heuristic_scores(query, result)
        llm_scores = await self._judge_response(
            query=query,
            response=result.response,
            context=context
        )
        blended_scores = self._blend_scores(llm_scores=llm_scores, heuristic_scores=heuristic_scores)
        return self._format_evaluation(result, blended_scores)

    def _format_evaluation(
        self,
        result: PipelineResult,
        scores: Dict[str, float]
    ) -> Dict[str, Any]:
        """Build the response object returned by the evaluation endpoints."""
        return {
            "pipeline_name": result.pipeline_name,
            "strategy": {
                "chunk_size": result.config.chunk_size,
                "chunk_overlap": result.config.chunk_overlap,
                "embedding_model": result.config.embedding_model,
                "reranking_enabled": result.config.reranking_enabled,
                "top_k": result.config.top_k,
                "description": result.config.description
            },
            "response": result.response,
            "scores": scores,
            "latency_ms": result.latency_ms,
            "cost_estimate": result.cost_estimate,
            "retrieved_chunks": len(result.retrieved_chunks),
            "token_count": result.token_count
        }

    def _build_context_excerpt(self, result: PipelineResult) -> str:
        """Use a short context excerpt for evaluation prompts."""
        return "\n".join([
            chunk.get("content", "")[:240]
            for chunk in result.retrieved_chunks[:3]
        ])

    def _can_try_grouped_eval(self, query: str, pipeline_results: List[PipelineResult]) -> bool:
        """Avoid grouped judging when the prompt is likely to overload a local model."""
        total_answer_chars = sum(len(result.response) for result in pipeline_results)
        total_context_chars = sum(
            sum(len(chunk.get("content", "")) for chunk in result.retrieved_chunks[:2])
            for result in pipeline_results
        )
        estimated_prompt_size = len(query) + total_answer_chars + total_context_chars
        return estimated_prompt_size <= 3200 and len(pipeline_results) <= 4

    async def _judge_all_responses(
        self,
        query: str,
        pipeline_results: List[PipelineResult]
    ) -> Optional[Dict[str, Dict[str, float]]]:
        """Score every pipeline in one Ollama call when enabled and small enough."""
        response_blocks = []
        expected_shape = {}

        for result in pipeline_results:
            expected_shape[result.pipeline_name] = {key: 0 for key in self.SCORE_KEYS}
            response_blocks.append(
                f"""Pipeline: {result.pipeline_name}
Context:
{self._build_context_excerpt(result)[:320] or "No retrieved context"}

Answer:
{result.response[:320]}"""
            )

        prompt = f"""Evaluate each pipeline answer for the user question below.
Use the retrieved context as the evidence source.
Be strict about correctness and grounding.
Return ONLY valid JSON using the exact pipeline keys shown.

Question:
{query[:240]}

Pipeline Answers:
{chr(10).join(response_blocks)}

Return JSON in exactly this shape:
{json.dumps(expected_shape)}
"""

        try:
            data = await self.ollama_client.generate(
                payload={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0,
                        "num_predict": 180
                    }
                },
                timeout=35.0
            )
            content = data.get("response", "").strip()
            raw_scores = self._extract_json_object(content)
            if not isinstance(raw_scores, dict):
                return None

            normalized_scores = {}
            for result in pipeline_results:
                pipeline_scores = raw_scores.get(result.pipeline_name)
                if not isinstance(pipeline_scores, dict):
                    return None
                normalized_scores[result.pipeline_name] = self._normalize_scores(pipeline_scores)

            if self._scores_look_unreliable(normalized_scores):
                return None

            return normalized_scores
        except Exception:
            return None

    async def _judge_response(
        self,
        query: str,
        response: str,
        context: str
    ) -> Dict[str, float]:
        """Use local Ollama to judge a single response quality."""
        prompt = f"""Evaluate this answer for a retrieval-augmented QA system.
Use the provided context as the source of truth.
Penalize answers that add unsupported details.
Return ONLY valid JSON.

Question: {query[:140]}
Context: {context[:420]}
Answer: {response[:360]}

Required JSON:
{{"accuracy": <0-100>, "relevance": <0-100>, "completeness": <0-100>, "coherence": <0-100>, "groundedness": <0-100>}}
"""

        try:
            data = await self.ollama_client.generate(
                payload={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0,
                        "num_predict": 90
                    }
                },
                timeout=25.0
            )

            scores = self._extract_json_object(data.get("response", ""))
            if not isinstance(scores, dict):
                return self._mock_scores()

            normalized = self._normalize_scores(scores)
            if self._single_score_looks_unreliable(normalized):
                return self._mock_scores()
            return normalized
        except Exception:
            return self._mock_scores()

    def _compute_heuristic_scores(
        self,
        query: str,
        result: PipelineResult
    ) -> Dict[str, float]:
        """Derive lightweight local quality signals from query, answer, and retrieved context."""
        answer = result.response or ""
        context = " ".join(chunk.get("content", "") for chunk in result.retrieved_chunks[:3])

        query_terms = self._keywords(query)
        answer_terms = self._keywords(answer)
        context_terms = self._keywords(context)

        query_coverage = self._overlap_ratio(query_terms, answer_terms)
        context_coverage = self._overlap_ratio(answer_terms, context_terms)
        answer_support = self._support_ratio(answer, context_terms)

        answer_sentences = max(1, len(re.findall(r"[.!?]+", answer)) or 1)
        answer_length = len(answer.split())
        completeness = min(1.0, max(0.25, (answer_length / 80.0)))
        if answer_length < 12:
            completeness *= 0.6

        unsupported_penalty = 0.15 if answer_terms and context_terms and context_coverage < 0.25 else 0.0
        empty_penalty = 0.30 if "not in the context" in answer.lower() and context else 0.0

        heuristic = {
            "accuracy": max(0.0, min(1.0, (0.55 * answer_support) + (0.45 * context_coverage) - unsupported_penalty - empty_penalty)),
            "relevance": max(0.0, min(1.0, (0.75 * query_coverage) + (0.25 * min(1.0, answer_length / 60.0)))),
            "completeness": max(0.0, min(1.0, completeness * (0.65 + 0.35 * query_coverage))),
            "coherence": max(0.0, min(1.0, 0.55 + min(0.35, answer_sentences * 0.08) - (0.10 if answer_length < 8 else 0.0))),
            "groundedness": max(0.0, min(1.0, (0.65 * context_coverage) + (0.35 * answer_support) - unsupported_penalty))
        }
        heuristic["overall"] = self._compute_weighted_overall(heuristic)
        return heuristic

    def _blend_scores(
        self,
        llm_scores: Dict[str, float],
        heuristic_scores: Dict[str, float]
    ) -> Dict[str, float]:
        """Blend LLM judgments with local heuristics; heuristics dominate when the model is uncertain."""
        blended = {}
        for key in self.SCORE_KEYS:
            llm_value = llm_scores.get(key, 0.75)
            heuristic_value = heuristic_scores.get(key, 0.75)
            weight = 0.60 if key in {"accuracy", "relevance", "groundedness"} else 0.50
            blended[key] = max(0.0, min(1.0, (weight * llm_value) + ((1 - weight) * heuristic_value)))

        blended["overall"] = self._compute_weighted_overall(blended)
        return blended

    def _extract_json_object(self, content: str) -> Optional[Dict[str, Any]]:
        """Extract the first JSON object from model output."""
        if not content:
            return None

        content = content.strip()
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            content = json_match.group()

        content = content.replace("'", '"')
        content = re.sub(r",\s*([}\]])", r"\1", content)

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return None

    def _normalize_scores(self, scores: Dict[str, Any]) -> Dict[str, float]:
        """Normalize raw 0-100 scores to 0-1."""
        normalized = {}
        for key in self.SCORE_KEYS:
            value = scores.get(key, 75)
            if isinstance(value, (int, float)):
                normalized[key] = min(1.0, max(0.0, value / 100.0))
            else:
                normalized[key] = 0.75

        normalized["overall"] = self._compute_weighted_overall(normalized)
        return normalized

    def _compute_weighted_overall(self, scores: Dict[str, float]) -> float:
        """Compute overall score with stronger emphasis on correctness and grounding."""
        return sum(scores.get(key, 0.0) * weight for key, weight in self.OVERALL_WEIGHTS.items())

    def _scores_look_unreliable(self, scores_by_pipeline: Dict[str, Dict[str, float]]) -> bool:
        """Detect degenerate grouped evaluation output and trigger fallback."""
        if not scores_by_pipeline:
            return True

        all_overalls = [round(scores.get("overall", 0.0), 3) for scores in scores_by_pipeline.values()]
        if len(set(all_overalls)) <= 1:
            return True

        extreme_values = 0
        total_values = 0
        for scores in scores_by_pipeline.values():
            for key in self.SCORE_KEYS:
                total_values += 1
                value = scores.get(key, 0.0)
                if value <= 0.01 or value >= 0.99:
                    extreme_values += 1

        return extreme_values >= max(4, total_values // 2)

    def _single_score_looks_unreliable(self, scores: Dict[str, float]) -> bool:
        """Detect obviously bad single-pipeline judge output."""
        values = [scores.get(key, 0.0) for key in self.SCORE_KEYS]
        return len({round(value, 3) for value in values}) <= 1 and (values[0] <= 0.05 or values[0] >= 0.95)

    def _mock_scores(self) -> Dict[str, float]:
        """Fallback baseline scores when the local judge cannot be trusted."""
        base_scores = {
            "accuracy": 0.78,
            "relevance": 0.80,
            "completeness": 0.74,
            "coherence": 0.82,
            "groundedness": 0.79
        }
        base_scores["overall"] = self._compute_weighted_overall(base_scores)
        return base_scores

    def _keywords(self, text: str) -> Set[str]:
        """Extract lightweight content terms for overlap-based heuristics."""
        return {
            token
            for token in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
            if token not in self.STOPWORDS
        }

    def _overlap_ratio(self, source_terms: Set[str], target_terms: Set[str]) -> float:
        """How much of the source term set appears in the target term set."""
        if not source_terms:
            return 0.0
        return len(source_terms & target_terms) / len(source_terms)

    def _support_ratio(self, answer: str, context_terms: Set[str]) -> float:
        """Estimate how much of the answer vocabulary is supported by retrieved context."""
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

    def generate_recommendation(
        self,
        evaluations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate a recommendation based on all evaluations."""
        if not evaluations:
            return {"message": "No evaluations available"}

        ranked = sorted(
            evaluations,
            key=lambda item: (
                item["scores"]["overall"],
                item["scores"]["accuracy"],
                item["scores"]["groundedness"],
                item["scores"]["relevance"],
                -item["latency_ms"]
            ),
            reverse=True
        )

        best_overall = ranked[0]
        best_by_accuracy = max(evaluations, key=lambda x: (x["scores"]["accuracy"], x["scores"]["groundedness"]))
        best_by_relevance = max(evaluations, key=lambda x: (x["scores"]["relevance"], x["scores"]["accuracy"]))
        best_by_cost = min(evaluations, key=lambda x: x["cost_estimate"])
        best_by_speed = min(evaluations, key=lambda x: x["latency_ms"])
        baseline = evaluations[0]

        accuracy_improvement = (
            (best_by_accuracy["scores"]["accuracy"] - baseline["scores"]["accuracy"])
            / baseline["scores"]["accuracy"] * 100
        ) if baseline["scores"]["accuracy"] > 0 else 0

        cost_savings = (
            (baseline["cost_estimate"] - best_by_cost["cost_estimate"])
            / baseline["cost_estimate"] * 100
        ) if baseline["cost_estimate"] > 0 else 0

        speed_improvement = (
            (baseline["latency_ms"] - best_by_speed["latency_ms"])
            / baseline["latency_ms"] * 100
        ) if baseline["latency_ms"] > 0 else 0

        return {
            "best_overall": {
                "pipeline": best_overall["pipeline_name"],
                "score": best_overall["scores"]["overall"],
                "strategy": best_overall["strategy"]
            },
            "best_accuracy": {
                "pipeline": best_by_accuracy["pipeline_name"],
                "score": best_by_accuracy["scores"]["accuracy"]
            },
            "best_relevance": {
                "pipeline": best_by_relevance["pipeline_name"],
                "score": best_by_relevance["scores"]["relevance"]
            },
            "fastest": {
                "pipeline": best_by_speed["pipeline_name"],
                "latency_ms": best_by_speed["latency_ms"]
            },
            "cheapest": {
                "pipeline": best_by_cost["pipeline_name"],
                "cost": best_by_cost["cost_estimate"]
            },
            "improvements": {
                "accuracy_improvement_pct": round(accuracy_improvement, 1),
                "cost_savings_pct": round(cost_savings, 1),
                "speed_improvement_pct": round(speed_improvement, 1)
            },
            "summary": self._generate_summary(best_overall, accuracy_improvement, cost_savings)
        }

    def _generate_summary(
        self,
        best_pipeline: Dict[str, Any],
        accuracy_improvement: float,
        cost_savings: float
    ) -> str:
        """Generate a human-readable summary."""
        summary_parts = [
            f"For your data, **{best_pipeline['pipeline_name']}** performs best overall "
            f"with a weighted score of {best_pipeline['scores']['overall']:.1%}."
        ]

        if accuracy_improvement > 5:
            summary_parts.append(
                f"This represents a **{accuracy_improvement:.0f}% accuracy improvement** "
                "compared to the baseline configuration."
            )

        if cost_savings > 5:
            summary_parts.append(
                f"You could also save **{cost_savings:.0f}% on costs** by using the most economical pipeline."
            )

        strategy = best_pipeline["strategy"]
        summary_parts.append(
            f"\nRecommended configuration: chunk_size={strategy['chunk_size']}, "
            f"embedding={strategy['embedding_model']}, "
            f"reranking={'enabled' if strategy['reranking_enabled'] else 'disabled'}."
        )

        return " ".join(summary_parts)
