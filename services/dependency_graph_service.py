from pathlib import Path
from typing import Any

from backend.core.config import load_settings
from services.neo4j_graph_store import GraphStore, create_graph_store
from services.python_parser import PythonParserService


def function_key(file_path: str, function: dict[str, Any]) -> str:
    class_name = function.get("class_name")
    name = function["name"]
    qualified = f"{class_name}.{name}" if class_name else name
    return f"{file_path}::{qualified}"


def function_display_name(function: dict[str, Any]) -> str:
    class_name = function.get("class_name")
    return f"{class_name}.{function['name']}" if class_name else function["name"]


class DependencyGraphService:
    """Build function call and import relationships from parsed Python repos."""

    def __init__(
        self,
        parser: PythonParserService | None = None,
        graph_store: GraphStore | None = None,
    ) -> None:
        self._parser = parser or PythonParserService()
        self._store = graph_store or create_graph_store(load_settings())

    def build(self, repo_path: Path | str) -> dict[str, Any]:
        parsed = self._parser.parse_repository(repo_path)
        return self.build_from_parsed(parsed)

    def build_from_parsed(self, parsed: dict[str, Any]) -> dict[str, Any]:
        graph = self._build_from_parsed(parsed)
        self._store.save(graph)
        return graph

    def get_graph(self, repo_path: Path | str) -> dict[str, Any]:
        root = str(Path(repo_path).expanduser().resolve())
        cached = self._store.load(root)
        if cached is not None:
            return cached
        return self.build(repo_path)

    def get_dependencies(
        self,
        repo_path: Path | str,
        function_name: str,
        *,
        file_path: str | None = None,
    ) -> dict[str, Any]:
        graph = self.get_graph(repo_path)
        node = self._find_node(graph, function_name, file_path=file_path)
        if node is None:
            raise ValueError(f"Function not found: {function_name}")

        node_id = node["id"]
        calls = [
            edge["target"]
            for edge in graph["edges"]
            if edge["type"] == "calls" and edge["source"] == node_id
        ]
        called_by = [
            edge["source"]
            for edge in graph["edges"]
            if edge["type"] == "calls" and edge["target"] == node_id
        ]
        imports = sorted(
            {
                edge["target"]
                for edge in graph["edges"]
                if edge["type"] == "imports" and edge["source"] == node["file_path"]
            }
        )

        return {
            "function": node["name"],
            "qualified_name": node["qualified_name"],
            "file_path": node["file_path"],
            "class_name": node["class_name"],
            "calls": calls,
            "called_by": called_by,
            "imports": imports,
        }

    @staticmethod
    def expand_neighbors(
        graph: dict[str, Any],
        seed_ids: list[str],
        *,
        depth: int = 1,
        max_related: int = 20,
        exclude_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return graph neighbors linked to search hits via CALLS edges."""
        if depth < 1:
            return []

        nodes_by_id = {node["id"]: node for node in graph["nodes"]}
        outgoing: dict[str, list[str]] = {}
        incoming: dict[str, list[str]] = {}

        for edge in graph["edges"]:
            if edge["type"] != "calls":
                continue
            target = edge["target"]
            if target not in nodes_by_id:
                continue
            source = edge["source"]
            outgoing.setdefault(source, []).append(target)
            incoming.setdefault(target, []).append(source)

        exclude = set(exclude_ids or ())
        seen = set(exclude)
        related: list[dict[str, Any]] = []
        frontier: list[tuple[str, str, int, str]] = []

        for seed_id in seed_ids:
            if seed_id not in nodes_by_id:
                continue
            for target_id in outgoing.get(seed_id, []):
                frontier.append((target_id, "calls", 1, seed_id))
            for source_id in incoming.get(seed_id, []):
                frontier.append((source_id, "called_by", 1, seed_id))

        while frontier and len(related) < max_related:
            node_id, relation, distance, seed_id = frontier.pop(0)
            if node_id in seen:
                continue
            seen.add(node_id)
            node = nodes_by_id.get(node_id)
            if node is None:
                continue

            related.append(
                {
                    "id": node_id,
                    "function_name": node["qualified_name"],
                    "file_path": node["file_path"],
                    "summary": "",
                    "relation": relation,
                    "distance": distance,
                    "seed_id": seed_id,
                }
            )

            if distance >= depth:
                continue
            for target_id in outgoing.get(node_id, []):
                if target_id not in seen:
                    frontier.append((target_id, "calls", distance + 1, seed_id))
            for source_id in incoming.get(node_id, []):
                if source_id not in seen:
                    frontier.append((source_id, "called_by", distance + 1, seed_id))

        return related[:max_related]

    def _build_from_parsed(self, parsed: dict[str, Any]) -> dict[str, Any]:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        lookup: dict[str, list[str]] = {}

        for file_result in parsed["files"]:
            file_path = file_result["file"]
            for imported in file_result.get("imports", []):
                edges.append(
                    {
                        "source": file_path,
                        "target": imported,
                        "type": "imports",
                    }
                )

            for function in file_result["functions"]:
                node_id = function_key(file_path, function)
                qualified_name = function_display_name(function)
                nodes.append(
                    {
                        "id": node_id,
                        "name": function["name"],
                        "qualified_name": qualified_name,
                        "class_name": function.get("class_name"),
                        "file_path": file_path,
                        "calls": function.get("calls", []),
                    }
                )
                for key in {function["name"], qualified_name, node_id}:
                    lookup.setdefault(key, []).append(node_id)

        for file_result in parsed["files"]:
            file_path = file_result["file"]
            for function in file_result["functions"]:
                source_id = function_key(file_path, function)
                for call in function.get("calls", []):
                    target_id = self._resolve_call(call, file_path, lookup)
                    edges.append(
                        {
                            "source": source_id,
                            "target": target_id,
                            "type": "calls",
                            "call": call,
                        }
                    )

        return {
            "repo_path": parsed["repo_path"],
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": edges,
        }

    @staticmethod
    def _resolve_call(call: str, file_path: str, lookup: dict[str, list[str]]) -> str:
        candidates = lookup.get(call, [])
        if not candidates:
            return call

        for candidate in candidates:
            if candidate.startswith(f"{file_path}::"):
                return candidate
        if len(candidates) == 1:
            return candidates[0]
        return call

    @staticmethod
    def _find_node(
        graph: dict[str, Any],
        function_name: str,
        *,
        file_path: str | None,
    ) -> dict[str, Any] | None:
        matches = [
            node
            for node in graph["nodes"]
            if node["name"] == function_name
            or node["qualified_name"] == function_name
            or node["id"].endswith(f"::{function_name}")
        ]
        if file_path:
            matches = [node for node in matches if node["file_path"] == file_path]
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        if file_path:
            return matches[0]
        return matches[0]
