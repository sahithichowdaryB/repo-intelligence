"""Expand semantic search hits using the dependency graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.core.config import Settings, load_settings
from services.cache_service import CacheService, create_cache_service
from services.dependency_graph_service import DependencyGraphService
from services.graph_ranking import apply_graph_ranking
from services.qdrant_service import QdrantService
from services.search_service import SearchService


class GraphExpansionService:
    """Run Qdrant search, then re-rank with dependency-graph signals."""

    def __init__(
        self,
        search_service: SearchService | None = None,
        graph_service: DependencyGraphService | None = None,
        qdrant_service: QdrantService | None = None,
        cache_service: CacheService | None = None,
    ) -> None:
        self._search = search_service or SearchService()
        self._graph = graph_service or DependencyGraphService()
        self._qdrant = qdrant_service or QdrantService()
        self._cache = cache_service or create_cache_service()

    def search(
        self,
        query: str,
        *,
        repo_path: Path | str | None = None,
        top_k: int = 10,
        min_score: float | None = None,
        expand_graph: bool = False,
        graph_depth: int | None = None,
        max_related: int | None = None,
    ) -> dict[str, Any]:
        repo_path_str = str(repo_path) if repo_path is not None else None
        cache_key = self._cache.search_key(
            query,
            repo_path=repo_path_str,
            top_k=top_k,
            min_score=min_score,
            expand_graph=expand_graph,
            graph_depth=graph_depth if graph_depth is not None else load_settings().search_graph_depth,
            max_related=max_related if max_related is not None else load_settings().search_graph_max_related,
        )
        cached = self._cache.get_json(cache_key)
        if isinstance(cached, dict) and "results" in cached:
            return cached

        cfg = load_settings()
        search_limit = self._search_limit(top_k, expand_graph, cfg)
        results = self._search.search(query, top_k=search_limit, min_score=min_score)

        related: list[dict[str, Any]] = []
        graph_expanded = False

        if expand_graph and repo_path is not None and results:
            depth = graph_depth if graph_depth is not None else cfg.search_graph_depth
            limit = max_related if max_related is not None else cfg.search_graph_max_related
            graph = self._graph.get_graph(repo_path)
            seed_ids = [item["id"] for item in results if item.get("id")]
            neighbors = self._graph.expand_neighbors(
                graph,
                seed_ids,
                depth=depth,
                max_related=limit,
                exclude_ids=set(),
            )
            self._attach_summaries(neighbors)
            results, related = apply_graph_ranking(
                results,
                neighbors,
                top_k=top_k,
                boost_weight=cfg.search_graph_boost_weight,
                direct_boost_weight=cfg.search_graph_direct_boost_weight,
                neighbor_factor=cfg.search_graph_neighbor_factor,
                distance_decay=cfg.search_graph_distance_decay,
                orphan_penalty=cfg.search_graph_orphan_penalty,
                min_promoted_score=cfg.search_graph_min_promoted_score,
            )
            graph_expanded = True

        payload = {
            "results": results,
            "related": related,
            "graph_expanded": graph_expanded,
        }
        self._cache.set_json(cache_key, payload)
        return payload

    @staticmethod
    def _search_limit(top_k: int, expand_graph: bool, cfg: Settings) -> int:
        if not expand_graph:
            return top_k
        expanded = top_k * cfg.search_graph_candidate_multiplier
        return min(max(expanded, top_k), cfg.rerank_max_candidates)

    def _attach_summaries(self, related: list[dict[str, Any]]) -> None:
        for item in related:
            if item.get("summary"):
                continue
            record = self._qdrant.get(item["id"])
            item["summary"] = record.summary if record else ""


def expand_neighbors(
    graph: dict[str, Any],
    seed_ids: list[str],
    *,
    depth: int = 1,
    max_related: int = 20,
    exclude_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """BFS over CALLS edges from search hit ids (module-level helper for tests)."""
    return DependencyGraphService.expand_neighbors(
        graph,
        seed_ids,
        depth=depth,
        max_related=max_related,
        exclude_ids=exclude_ids,
    )
