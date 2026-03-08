"""
Shared Ollama client with bounded concurrency.
"""

import asyncio
import os
from typing import Any, Dict, Optional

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
        """Call Ollama's generate endpoint under the shared concurrency cap."""
        client = await self._get_client()
        assert OllamaClient._semaphore is not None

        async with OllamaClient._semaphore:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=timeout
            )
            response.raise_for_status()
            return response.json()

    @classmethod
    async def aclose(cls) -> None:
        """Close the shared HTTP client during app shutdown."""
        if cls._client is not None:
            await cls._client.aclose()
            cls._client = None
