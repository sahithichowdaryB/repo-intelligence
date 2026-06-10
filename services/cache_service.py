"""Redis cache for hot search and ask results."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import redis

from backend.core.config import Settings, load_settings

logger = logging.getLogger(__name__)


def _stable_key(prefix: str, payload: dict[str, Any]) -> str:
    normalized = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha256(normalized.encode()).hexdigest()[:32]
    return f"repo-intelligence:{prefix}:{digest}"


class CacheService:
    """JSON get/set wrapper around Redis."""

    def __init__(
        self,
        url: str,
        *,
        enabled: bool = True,
        ttl_seconds: int = 300,
        client: redis.Redis | None = None,
    ) -> None:
        self._enabled = enabled
        self._ttl = ttl_seconds
        self._client = client or redis.Redis.from_url(url, decode_responses=True)

    def get_json(self, key: str) -> dict[str, Any] | list[Any] | None:
        if not self._enabled:
            return None
        try:
            raw = self._client.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.debug("Cache miss/error for %s: %s", key, exc)
            return None

    def set_json(self, key: str, value: dict[str, Any] | list[Any]) -> None:
        if not self._enabled:
            return
        try:
            self._client.setex(key, self._ttl, json.dumps(value, default=str))
        except Exception as exc:
            logger.debug("Cache set failed for %s: %s", key, exc)

    def search_key(
        self,
        query: str,
        *,
        repo_path: str | None,
        top_k: int,
        min_score: float | None,
        expand_graph: bool,
        graph_depth: int,
        max_related: int,
    ) -> str:
        return _stable_key(
            "search",
            {
                "query": query,
                "repo_path": repo_path,
                "top_k": top_k,
                "min_score": min_score,
                "expand_graph": expand_graph,
                "graph_depth": graph_depth,
                "max_related": max_related,
            },
        )

    def ask_key(
        self,
        question: str,
        *,
        repo_path: str | None,
        top_k: int,
        min_score: float | None,
        expand_graph: bool,
        graph_depth: int,
        max_related: int,
        include_source: bool,
        prefer_llm: bool,
    ) -> str:
        return _stable_key(
            "ask",
            {
                "question": question,
                "repo_path": repo_path,
                "top_k": top_k,
                "min_score": min_score,
                "expand_graph": expand_graph,
                "graph_depth": graph_depth,
                "max_related": max_related,
                "include_source": include_source,
                "prefer_llm": prefer_llm,
            },
        )


class NoOpCacheService(CacheService):
    """Disabled cache for tests and offline mode."""

    def __init__(self) -> None:
        self._enabled = False
        self._ttl = 0
        self._client = None  # type: ignore[assignment]

    def get_json(self, key: str) -> dict[str, Any] | list[Any] | None:
        return None

    def set_json(self, key: str, value: dict[str, Any] | list[Any]) -> None:
        return None


def create_cache_service(cfg: Settings | None = None) -> CacheService:
    settings = cfg or load_settings()
    if not settings.redis_enabled:
        return NoOpCacheService()
    return CacheService(
        settings.redis_url,
        enabled=True,
        ttl_seconds=settings.redis_ttl_seconds,
    )
