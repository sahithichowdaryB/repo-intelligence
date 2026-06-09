"""Classify questions and decide retrieval vs Cursor LLM routing."""

from __future__ import annotations

import re
from typing import Literal

Intent = Literal["lookup", "explain", "reasoning", "generate"]
Route = Literal["retrieval", "cursor"]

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
_LOOKUP = re.compile(
    r"\b(?:where|find|locate|which file|who calls|callers|callees|"
    r"used in|imported by|references)\b",
    re.I,
)
_EXPLAIN = re.compile(
    r"\b(?:what does|explain|describe|how does|summarize|overview|purpose of)\b",
    re.I,
)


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


def decide_route(
    *,
    question: str,
    confidence: float | None,
    has_results: bool,
    cursor_available: bool,
    prefer_llm: bool = False,
    threshold: float = 0.35,
) -> Route:
    """Choose retrieval-only or Cursor based on intent and retrieval confidence."""
    if prefer_llm and cursor_available:
        return "cursor"

    intent = classify_intent(question)

    if intent in ("generate", "reasoning"):
        return "cursor" if cursor_available else "retrieval"

    if not has_results:
        return "cursor" if cursor_available else "retrieval"

    if intent in ("lookup", "explain") and confidence is not None and confidence >= threshold:
        return "retrieval"

    return "cursor" if cursor_available else "retrieval"
