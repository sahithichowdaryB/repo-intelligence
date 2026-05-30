from pathlib import Path
from typing import Any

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

    def __init__(self, parser: PythonParserService | None = None) -> None:
        self._parser = parser or PythonParserService()
        self._graphs: dict[str, dict[str, Any]] = {}

    def build(self, repo_path: Path | str) -> dict[str, Any]:
        root = str(Path(repo_path).expanduser().resolve())
        parsed = self._parser.parse_repository(root)
        graph = self._build_from_parsed(parsed)
        self._graphs[root] = graph
        return graph

    def get_graph(self, repo_path: Path | str) -> dict[str, Any]:
        root = str(Path(repo_path).expanduser().resolve())
        if root not in self._graphs:
            return self.build(repo_path)
        return self._graphs[root]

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
