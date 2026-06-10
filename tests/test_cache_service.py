from unittest.mock import MagicMock

import pytest

from services.cache_service import CacheService, NoOpCacheService, _stable_key


def test_stable_key_is_deterministic():
    payload = {"query": "jwt", "top_k": 5}
    assert _stable_key("search", payload) == _stable_key("search", payload)


def test_noop_cache_always_misses():
    cache = NoOpCacheService()
    key = cache.search_key("jwt", repo_path=None, top_k=5, min_score=None, expand_graph=False, graph_depth=1, max_related=20)
    assert cache.get_json(key) is None
    cache.set_json(key, {"results": []})
    assert cache.get_json(key) is None


def test_cache_service_round_trip():
    client = MagicMock()
    client.get.return_value = None
    stored: dict[str, str] = {}

    def setex(key, ttl, value):
        stored[key] = value

    client.setex.side_effect = setex
    client.get.side_effect = lambda key: stored.get(key)

    cache = CacheService("redis://localhost:6379/0", ttl_seconds=60, client=client)
    key = cache.ask_key(
        "Where is JWT validated?",
        repo_path="/repo",
        top_k=5,
        min_score=0.3,
        expand_graph=False,
        graph_depth=1,
        max_related=20,
        include_source=True,
        prefer_llm=False,
    )
    payload = {"answer": "In auth.py", "question": "Where is JWT validated?"}
    cache.set_json(key, payload)

    client.setex.assert_called_once()
    assert client.setex.call_args.args[1] == 60

    client.get.return_value = stored[key]
    assert cache.get_json(key) == payload
