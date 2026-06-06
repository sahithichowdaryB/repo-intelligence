"""Blend dependency-graph signals into search result ranking."""

from __future__ import annotations

from typing import Any


def apply_graph_ranking(
    results: list[dict[str, Any]],
    neighbors: list[dict[str, Any]],
    *,
    top_k: int,
    boost_weight: float = 0.2,
    direct_boost_weight: float = 0.45,
    neighbor_factor: float = 0.8,
    distance_decay: float = 0.7,
    orphan_penalty: float = 0.12,
    min_promoted_score: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Re-rank search hits using graph connectivity; return (results, extra_related)."""
    if not results:
        return [], neighbors

    by_id: dict[str, dict[str, Any]] = {}
    for item in results:
        entry = dict(item)
        entry.setdefault("graph_boost", 0.0)
        entry["graph_source"] = "search"
        by_id[item["id"]] = entry

    seed_scores = {item["id"]: float(item.get("score") or 0.0) for item in results}
    top_seed_id = max(results, key=lambda item: float(item.get("score") or 0.0))["id"]

    for neighbor in neighbors:
        node_id = neighbor["id"]
        seed_id = neighbor["seed_id"]
        seed_score = seed_scores.get(seed_id, 0.0)
        if seed_score <= 0:
            continue

        distance = int(neighbor.get("distance") or 1)
        decay = distance_decay ** max(distance - 1, 0)
        if seed_id == top_seed_id and distance == 1:
            boost = seed_score * direct_boost_weight
        else:
            boost = seed_score * boost_weight * decay

        if node_id in by_id:
            current = by_id[node_id]
            current["graph_boost"] = float(current.get("graph_boost") or 0.0) + boost
            current["score"] = min(1.0, float(current["score"]) + boost)
            if current.get("graph_source") == "search":
                current["graph_seed_id"] = seed_id
            continue

        promoted_score = seed_score * neighbor_factor * decay
        if promoted_score < min_promoted_score:
            continue

        by_id[node_id] = {
            "id": node_id,
            "function_name": neighbor["function_name"],
            "file_path": neighbor["file_path"],
            "summary": neighbor.get("summary") or "",
            "score": min(1.0, promoted_score),
            "retrieval_score": None,
            "rerank_score": None,
            "graph_boost": promoted_score,
            "graph_source": "graph",
            "graph_seed_id": seed_id,
            "graph_relation": neighbor.get("relation"),
            "graph_distance": distance,
        }

    if len(by_id) > 1 and neighbors:
        top_component = _top_seed_component(top_seed_id, neighbors)
        _apply_orphan_penalty(by_id, top_component, orphan_penalty)

    ranked = sorted(by_id.values(), key=lambda item: float(item["score"]), reverse=True)
    final = ranked[:top_k]
    final_ids = {item["id"] for item in final}
    extra_related = [neighbor for neighbor in neighbors if neighbor["id"] not in final_ids]
    return final, extra_related


def _top_seed_component(
    top_seed_id: str,
    neighbors: list[dict[str, Any]],
) -> set[str]:
    component = {top_seed_id}
    for neighbor in neighbors:
        if neighbor["seed_id"] == top_seed_id:
            component.add(neighbor["id"])
        if neighbor["id"] == top_seed_id:
            component.add(neighbor["seed_id"])
    return component


def _apply_orphan_penalty(
    by_id: dict[str, dict[str, Any]],
    top_component: set[str],
    orphan_penalty: float,
) -> None:
    """Demote hits outside the top seed's graph cluster."""
    for node_id, item in by_id.items():
        if node_id in top_component:
            continue
        item["score"] = max(0.0, float(item["score"]) - orphan_penalty)
        item["graph_orphan"] = True
