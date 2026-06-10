"""Assemble compressed, relevance-ranked context for LLM invocation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from parsers import TreeSitterParser
from services.search_text import build_rerank_passage
from services.summary_service import extract_function_source

DEFAULT_MAX_CHARS = 12_000
DEFAULT_MAX_CHUNKS = 5


def _chunk_score(chunk: dict[str, Any]) -> float:
    return float(chunk.get("score") or 0.0)


def _dedupe_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for chunk in chunks:
        chunk_id = str(chunk.get("id") or "")
        if chunk_id and chunk_id in seen:
            continue
        if chunk_id:
            seen.add(chunk_id)
        unique.append(chunk)
    return unique


def _qualified_name(function: dict[str, Any]) -> str:
    class_name = function.get("class_name")
    name = function["name"]
    return f"{class_name}.{name}" if class_name else name


def _find_function_in_parse(parsed: dict[str, Any], function_name: str) -> dict[str, Any] | None:
    for function in parsed.get("functions", []):
        qualified = _qualified_name(function)
        if qualified == function_name or function["name"] == function_name:
            return function
    return None


class ContextBuilder:
    """Assemble compressed, relevance-ranked context for LLM invocation."""

    def __init__(self, parser: TreeSitterParser | None = None) -> None:
        self._parser = parser or TreeSitterParser()

    def build(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        *,
        include_source: bool = True,
        max_chars: int = DEFAULT_MAX_CHARS,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
    ) -> str:
        """Return a token-budgeted context string from ranked search/graph chunks."""
        if not query.strip():
            raise ValueError("Query must not be empty")

        ranked = sorted(_dedupe_chunks(chunks), key=_chunk_score, reverse=True)
        selected = ranked[:max_chunks]

        header = f"Question: {query.strip()}\n\nRelevant code context:"
        if not selected:
            return f"{header}\n\nNo relevant indexed functions were found."[:max_chars]

        parts: list[str] = [header]
        remaining = max(max_chars - len(header), 0)
        parse_cache: dict[str, dict[str, Any]] = {}

        for index, chunk in enumerate(selected, start=1):
            if remaining <= 0:
                break

            block = self._format_chunk(
                index,
                chunk,
                include_source=include_source,
                parse_cache=parse_cache,
            )
            if not block:
                continue

            candidate = f"\n{block}"
            if len(candidate) > remaining:
                trimmed = candidate[:remaining].rstrip()
                if trimmed:
                    parts.append(trimmed)
                break

            parts.append(candidate)
            remaining -= len(candidate)

        return "".join(parts).strip()

    def _format_chunk(
        self,
        index: int,
        chunk: dict[str, Any],
        *,
        include_source: bool,
        parse_cache: dict[str, dict[str, Any]],
    ) -> str:
        metadata = build_rerank_passage(chunk).strip()
        if not metadata:
            return ""

        lines = [f"\n[{index}] {metadata}"]

        relation = chunk.get("graph_relation") or chunk.get("relation")
        if relation:
            distance = chunk.get("graph_distance") or chunk.get("distance")
            if distance:
                lines.append(f"Graph: {relation} (distance {distance})")
            else:
                lines.append(f"Graph: {relation}")

        if include_source:
            source = self._resolve_source(chunk, parse_cache)
            if source:
                lines.extend(["", "```python", source, "```"])

        return "\n".join(lines)

    def _resolve_source(
        self,
        chunk: dict[str, Any],
        parse_cache: dict[str, dict[str, Any]],
    ) -> str:
        file_path = str(chunk.get("file_path") or "").strip()
        function_name = str(chunk.get("function_name") or "").strip()
        if not file_path or not function_name:
            return ""

        line_start = chunk.get("line_start")
        line_end = chunk.get("line_end")
        if line_start is not None and line_end is not None:
            return extract_function_source(file_path, int(line_start), int(line_end))

        path = Path(file_path)
        if not path.is_file():
            return ""

        if file_path not in parse_cache:
            try:
                parse_cache[file_path] = self._parser.parse_file(path)
            except (OSError, ValueError):
                return ""

        function = _find_function_in_parse(parse_cache[file_path], function_name)
        if function is None:
            return ""

        return extract_function_source(
            file_path,
            function["line_start"],
            function["line_end"],
        )
