"""Answer repository questions via retrieval or Cursor."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from backend.core.config import Settings, load_settings
from retrieval.context_builder import ContextBuilder
from services.cache_service import CacheService, create_cache_service
from services.cursor_answer_service import AnswerProvider
from services.llm_answer_service import answer_provider_name, create_answer_service
from services.graph_expansion_service import GraphExpansionService
from services.query_router import (
    RoutingThresholds,
    classify_intent,
    compute_retrieval_signals,
    decide_route,
)

logger = logging.getLogger(__name__)


def filter_relevant_sources(
    results: list[dict[str, Any]],
    *,
    min_score: float,
) -> list[dict[str, Any]]:
    """Drop weak search hits but always keep the top result."""
    if not results:
        return []
    top = results[0]
    filtered = [item for item in results if float(item.get("score") or 0.0) >= min_score]
    if top not in filtered:
        return [top, *filtered]
    return filtered or [top]


def format_retrieval_answer(
    question: str,
    results: list[dict[str, Any]],
    related: list[dict[str, Any]],
) -> str:
    """Build a plain-text answer from search hits and graph neighbors."""
    if not results:
        return (
            f'No matching code symbols were found in the indexed repository for: "{question}". '
            "Try indexing the repository first or rephrasing the question."
        )

    lines = [
        f'Relevant matches for: "{question}"',
        "",
    ]

    for index, result in enumerate(results, start=1):
        record_type = str(result.get("record_type") or "function")
        name = result.get("function_name") or "unknown"
        file_path = result.get("file_path") or "unknown file"
        summary = str(result.get("summary") or "").strip() or "No summary available."
        score = result.get("score")
        score_text = f" (relevance {float(score):.2f})" if score is not None else ""

        if record_type == "entry_point":
            label = "Entry point"
        elif record_type == "import":
            label = f"Import ({result.get('import_module') or name})"
        else:
            label = name

        lines.append(f"{index}. {label} — {file_path}{score_text}")
        lines.append(f"   {summary}")

        calls = result.get("calls")
        if calls:
            if isinstance(calls, str):
                call_text = calls
            else:
                call_text = ", ".join(str(call) for call in calls[:10])
            if call_text:
                lines.append(f"   Calls: {call_text}")

        graph_source = result.get("graph_source")
        if graph_source == "graph":
            relation = result.get("graph_relation") or "related"
            lines.append(f"   Included via call graph ({relation}).")

        lines.append("")

    if related:
        lines.append("Related functions from the call graph:")
        for neighbor in related[:5]:
            name = neighbor.get("function_name") or "unknown"
            file_path = neighbor.get("file_path") or "unknown file"
            relation = neighbor.get("relation") or "related"
            summary = str(neighbor.get("summary") or "").strip()
            entry = f"- {name} ({relation}) — {file_path}"
            if summary:
                entry += f": {summary}"
            lines.append(entry)

    return "\n".join(lines).strip()


class AskService:
    """Retrieve repository knowledge and answer locally or via Cursor."""

    def __init__(
        self,
        search_graph: GraphExpansionService | None = None,
        context_builder: ContextBuilder | None = None,
        answer_service: AnswerProvider | None = None,
        cache_service: CacheService | None = None,
    ) -> None:
        self._search_graph = search_graph or GraphExpansionService()
        self._context_builder = context_builder or ContextBuilder()
        self._answer_override = answer_service
        self._cache = cache_service or create_cache_service()

    def ask(
        self,
        question: str,
        *,
        repo_path: Path | str | None = None,
        top_k: int = 5,
        min_score: float | None = None,
        expand_graph: bool = False,
        graph_depth: int = 1,
        max_related: int = 20,
        include_source: bool = True,
        prefer_llm: bool = False,
    ) -> dict[str, Any]:
        text = question.strip()
        if not text:
            raise ValueError("Question must not be empty")

        repo_path_str = str(repo_path) if repo_path is not None else None
        cache_key = self._cache.ask_key(
            text,
            repo_path=repo_path_str,
            top_k=top_k,
            min_score=min_score,
            expand_graph=expand_graph,
            graph_depth=graph_depth,
            max_related=max_related,
            include_source=include_source,
            prefer_llm=prefer_llm,
        )
        cached = self._cache.get_json(cache_key)
        if isinstance(cached, dict) and "answer" in cached:
            return cached

        cfg = load_settings()
        payload = self._search_graph.search(
            text,
            repo_path=repo_path,
            top_k=top_k,
            min_score=min_score,
            expand_graph=expand_graph,
            graph_depth=graph_depth,
            max_related=max_related,
        )
        results = payload["results"]
        related = payload["related"]
        relevant_results = filter_relevant_sources(
            results,
            min_score=cfg.ask_min_source_score,
        )

        context_chunks = list(relevant_results)
        if expand_graph:
            context_chunks.extend(related)

        context = self._context_builder.build(
            text,
            context_chunks,
            include_source=include_source,
        )

        signals = compute_retrieval_signals(
            results,
            related=related,
            graph_expanded=payload["graph_expanded"],
        )
        confidence = signals.top_score
        intent = classify_intent(text)
        answer_service = self._get_answer_service(cfg)
        llm_available = answer_service is not None
        route = decide_route(
            question=text,
            signals=signals,
            llm_available=llm_available,
            prefer_llm=prefer_llm,
            thresholds=RoutingThresholds(
                min_top_score=cfg.ask_retrieval_confidence_threshold,
                min_score_gap=cfg.ask_retrieval_min_score_gap,
                min_graph_coherence=cfg.ask_graph_coherence_threshold,
            ),
        )
        llm_provider = answer_provider_name(answer_service)
        fallback_reason: str | None = None
        if intent in ("reasoning", "generate") and route == "retrieval" and not llm_available:
            fallback_reason = (
                "No query-time LLM is configured "
                "(set OPENROUTER_API_KEY or CURSOR_API_KEY in .env and restart the server)"
            )

        if route == "llm" and answer_service is not None:
            try:
                result = answer_service.answer(
                    text,
                    context,
                    repo_path=str(repo_path) if repo_path else None,
                    sources=relevant_results,
                )
                citations = [
                    {
                        "function_name": citation.function_name,
                        "file_path": citation.file_path,
                    }
                    for citation in result.citations
                ]
                return self._cache_and_return(cache_key, {
                    "question": text,
                    "answer": result.answer,
                    "context": context,
                    "used_llm": True,
                    "route": "llm",
                    "llm_provider": llm_provider,
                    "intent": intent,
                    "confidence": confidence,
                    "sources": relevant_results,
                    "citations": citations,
                    "related": related,
                    "graph_expanded": payload["graph_expanded"],
                    "fallback_reason": None,
                })
            except ValueError as exc:
                logger.warning("LLM answer failed, falling back to retrieval: %s", exc)
                fallback_reason = f"LLM answer failed: {exc}"

        answer = format_retrieval_answer(text, relevant_results, related)
        if fallback_reason and intent in ("reasoning", "generate"):
            answer = (
                f"{answer}\n\nNote: {fallback_reason}. "
                "This is a function list, not a full explanation."
            )

        return self._cache_and_return(cache_key, {
            "question": text,
            "answer": answer,
            "context": context,
            "used_llm": False,
            "route": "retrieval",
            "llm_provider": None,
            "intent": intent,
            "confidence": confidence,
            "sources": relevant_results,
            "citations": [],
            "related": related,
            "graph_expanded": payload["graph_expanded"],
            "fallback_reason": fallback_reason,
        })

    def _cache_and_return(self, cache_key: str, payload: dict[str, Any]) -> dict[str, Any]:
        fallback = payload.get("fallback_reason")
        if isinstance(fallback, str) and fallback.startswith("LLM answer failed:"):
            return payload
        self._cache.set_json(cache_key, payload)
        return payload

    def _get_answer_service(self, cfg: Settings | None = None) -> AnswerProvider | None:
        if self._answer_override is not None:
            return self._answer_override
        return create_answer_service(cfg)
