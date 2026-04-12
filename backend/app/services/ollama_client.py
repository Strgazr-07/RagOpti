"""
Shared Ollama client with bounded concurrency and model fallback handling.
"""

import asyncio
import os
from typing import Any, Dict, Iterable, Optional

import httpx


def _read_positive_int(name: str, default: int) -> int:
    """Read a positive integer environment variable with a safe fallback."""
    try:
        return max(1, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


class OllamaClient:
    """Reuse one AsyncClient and throttle concurrent Ollama calls."""

    _client: Optional[httpx.AsyncClient] = None
    _client_lock = asyncio.Lock()
    _semaphore: Optional[asyncio.Semaphore] = None
    _resolved_model_map: Dict[str, str] = {}

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")

        if OllamaClient._semaphore is None:
            OllamaClient._semaphore = asyncio.Semaphore(
                _read_positive_int("OLLAMA_MAX_CONCURRENCY", 2)
            )

    async def _get_client(self) -> httpx.AsyncClient:
        """Create the shared HTTP client lazily."""
        if OllamaClient._client is None:
            async with OllamaClient._client_lock:
                if OllamaClient._client is None:
                    OllamaClient._client = httpx.AsyncClient()
        return OllamaClient._client

    async def generate(self, payload: Dict[str, Any], timeout: float = 90.0) -> Dict[str, Any]:
        return await self.generate_with_fallback(payload=payload, timeout=timeout)

    async def generate_with_fallback(
        self,
        payload: Dict[str, Any],
        timeout: float = 90.0,
        fallback_models: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Call Ollama's generate endpoint under the shared concurrency cap with model fallback."""
        client = await self._get_client()
        assert OllamaClient._semaphore is not None

        requested_model = payload.get("model")
        models_to_try = []
        cached_model = OllamaClient._resolved_model_map.get(str(requested_model))
        for model in [cached_model, requested_model, *(fallback_models or [])]:
            if model and model not in models_to_try:
                models_to_try.append(model)

        last_error: Optional[Exception] = None

        for model in models_to_try:
            request_payload = dict(payload)
            request_payload["model"] = model

            async with OllamaClient._semaphore:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=request_payload,
                    timeout=timeout,
                )

            if response.is_success:
                data = response.json()
                data["_resolved_model"] = model
                if requested_model and model:
                    OllamaClient._resolved_model_map[str(requested_model)] = str(model)
                return data

            error_text = self._extract_error_text(response)
            if response.status_code == 404 and "not found" in error_text.lower():
                last_error = httpx.HTTPStatusError(
                    f"Model '{model}' not available: {error_text}",
                    request=response.request,
                    response=response,
                )
                continue

            response.raise_for_status()

        if last_error is not None:
            raise last_error

        raise RuntimeError("No Ollama model candidates were available for generation.")

    @staticmethod
    def _extract_error_text(response: httpx.Response) -> str:
        try:
            data = response.json()
            if isinstance(data, dict):
                return str(data.get("error", data))
        except Exception:
            pass
        return response.text

    @classmethod
    async def aclose(cls) -> None:
        """Close the shared HTTP client during app shutdown."""
        if cls._client is not None:
            await cls._client.aclose()
            cls._client = None
