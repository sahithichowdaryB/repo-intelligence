"""Classify questions and decide retrieval vs Cursor LLM routing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

Intent = Literal["lookup", "explain", "reasoning", "generate"]
Route = Literal["retrieval", "llm"]

# Cursor-bound: code generation, refactoring, debugging, causal reasoning.
_GENERATE = re.compile(
    r"\b(?:refactor|rewrite|reimplement|implement|generate|create|write|add|build|"
    r"fix|patch|migrate|convert|design)\b",
    re.I,
)
_REASONING = re.compile(
    r"\b(?:why|debug|diagnose|root cause|what causes|what happens if|"
    r"compare|trade[- ]?off|should we|best way to)\b",
    re.I,
)
# Retrieval-bound: locate symbols, find usages, explain existing code.
_LOOKUP = re.compile(
    r"\b(?:where|find|locate|which file|who calls|callers|callees|"
    r"used in|imported by|references)\b",
    re.I,
)
_EXPLAIN = re.compile(
    r"\b(?:what does|explain|describe|how does|summarize|overview|purpose of)\b",
    re.I,
)

RETRIEVAL_INTENTS: frozenset[Intent] = frozenset({"lookup", "explain"})
CURSOR_INTENTS: frozenset[Intent] = frozenset({"generate", "reasoning"})


@dataclass(frozen=True)
class RetrievalSignals:
    """Confidence inputs for retrieval-only routing."""

    top_score: float | None
    score_gap: float | None
    has_results: bool
    graph_coherence: float


@dataclass(frozen=True)
class RoutingThresholds:
    """Configurable gates for trusting local retrieval."""

    min_top_score: float = 0.35
    min_score_gap: float = 0.08
    min_graph_coherence: float = 0.6


def classify_intent(question: str) -> Intent:
    """Map a natural-language question to a coarse intent bucket."""
    text = question.strip()
    if not text:
        return "explain"

    if _GENERATE.search(text):
        return "generate"
    if _REASONING.search(text):
        return "reasoning"
    if _LOOKUP.search(text):
        return "lookup"
    if _EXPLAIN.search(text):
        return "explain"
    return "explain"


def compute_score_gap(results: list[dict[str, Any]]) -> float | None:
    """Return top-score minus second-score when at least two hits exist."""
    if len(results) < 2:
        return None
    top = float(results[0].get("score") or 0.0)
    second = float(results[1].get("score") or 0.0)
    return top - second


def compute_graph_coherence(
    results: list[dict[str, Any]],
    *,
    graph_expanded: bool,
    top_k: int = 5,
) -> float:
    """Estimate whether top hits form a coherent call-graph cluster (0–1)."""
    if not results:
        return 0.0
    if not graph_expanded:
        return 1.0

    window = results[: max(1, min(top_k, len(results)))]
    connected = sum(1 for item in window if not item.get("graph_orphan"))
    return connected / len(window)


def compute_retrieval_signals(
    results: list[dict[str, Any]],
    *,
    related: list[dict[str, Any]] | None = None,
    graph_expanded: bool = False,
    top_k_for_coherence: int = 5,
) -> RetrievalSignals:
    """Derive routing confidence from search hits and optional graph expansion."""
    _ = related  # reserved for richer coherence checks
    has_results = bool(results)
    top_score = float(results[0]["score"]) if has_results else None
    return RetrievalSignals(
        top_score=top_score,
        score_gap=compute_score_gap(results),
        has_results=has_results,
        graph_coherence=compute_graph_coherence(
            results,
            graph_expanded=graph_expanded,
            top_k=top_k_for_coherence,
        ),
    )


def is_retrieval_confident(
    signals: RetrievalSignals,
    thresholds: RoutingThresholds,
) -> bool:
    """True when local retrieval is strong enough to skip the LLM."""
    if not signals.has_results:
        return False

    if signals.top_score is None or signals.top_score < thresholds.min_top_score:
        return False

    if signals.score_gap is not None and signals.score_gap < thresholds.min_score_gap:
        return False

    if signals.graph_coherence < thresholds.min_graph_coherence:
        return False

    return True


def decide_route(
    *,
    question: str,
    signals: RetrievalSignals,
    llm_available: bool,
    prefer_llm: bool = False,
    thresholds: RoutingThresholds | None = None,
    cursor_available: bool | None = None,
) -> Route:
    """Choose retrieval-only or an LLM provider based on intent and retrieval confidence."""
    if cursor_available is not None and llm_available is False:
        llm_available = cursor_available

    if prefer_llm and llm_available:
        return "llm"

    gates = thresholds or RoutingThresholds()
    intent = classify_intent(question)

    if intent in CURSOR_INTENTS:
        return "llm" if llm_available else "retrieval"

    if intent in RETRIEVAL_INTENTS and is_retrieval_confident(signals, gates):
        return "retrieval"

    if not signals.has_results:
        return "llm" if llm_available else "retrieval"

    return "llm" if llm_available else "retrieval"
