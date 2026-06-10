"""Answer repository questions via OpenRouter using compressed retrieval context."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from backend.core.config import Settings, load_settings, settings
from services.cursor_answer_service import AnswerProvider, AnswerResult, SourceCitation
from services.openrouter_client import call_openrouter_chat
from services.summary_service import _extract_json_object

logger = logging.getLogger(__name__)


def build_llm_answer_prompt(
    question: str,
    context: str,
    sources: list[dict[str, Any]],
) -> str:
    """Build a prompt that constrains the model to retrieved context and sources."""
    source_lines: list[str] = []
    for index, source in enumerate(sources, start=1):
        name = source.get("function_name") or "unknown"
        file_path = source.get("file_path") or "unknown file"
        source_lines.append(f"[{index}] {name} — {file_path}")

    sources_block = "\n".join(source_lines) if source_lines else "(none)"
    return f"""You are a codebase assistant for a repository intelligence system.

Answer the user's question using ONLY the retrieved context below.
Do not invent functions, files, or behavior that are not supported by the context.
When you rely on a function, cite it in the citations array using exact function_name and file_path values from the source list.
If the context is insufficient, say what is missing instead of guessing.

Indexed sources (use these exact names and paths in citations):
{sources_block}

Retrieved context:
{context}

Question: {question.strip()}

Return ONLY valid JSON with this exact shape:
{{"answer": "natural language answer", "citations": [{{"function_name": "name", "file_path": "path"}}]}}

Rules:
- answer must be plain natural language (no markdown fences).
- citations must list only sources you used; use an empty array when none apply.
- function_name and file_path must match one of the indexed sources when present.
"""


def _normalize_citation_key(function_name: str, file_path: str) -> tuple[str, str]:
    return function_name.strip(), file_path.strip()


def _source_lookup(sources: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for source in sources:
        name = str(source.get("function_name") or "").strip()
        file_path = str(source.get("file_path") or "").strip()
        if not name:
            continue
        lookup[_normalize_citation_key(name, file_path)] = source
        lookup[(name, "")] = source
    return lookup


def _parse_answer_json(text: str) -> dict[str, Any]:
    payload = _extract_json_object(text)
    answer = str(payload.get("answer") or "").strip()
    if not answer:
        raise ValueError("LLM response missing 'answer'")
    citations = payload.get("citations")
    if citations is None:
        citations = []
    if not isinstance(citations, list):
        raise ValueError("LLM response 'citations' must be an array")
    return {"answer": answer, "citations": citations}


def _resolve_citations(
    raw_citations: list[Any],
    sources: list[dict[str, Any]],
) -> list[SourceCitation]:
    if not raw_citations:
        return []

    lookup = _source_lookup(sources)
    resolved: list[SourceCitation] = []
    seen: set[tuple[str, str]] = set()

    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        name = str(item.get("function_name") or "").strip()
        file_path = str(item.get("file_path") or "").strip()
        if not name:
            continue

        matched = lookup.get(_normalize_citation_key(name, file_path))
        if matched is None:
            matched = lookup.get((name, ""))
        if matched is None:
            logger.debug("Dropping unknown citation: %s — %s", name, file_path)
            continue

        citation = SourceCitation(
            function_name=str(matched.get("function_name") or name),
            file_path=str(matched.get("file_path") or file_path),
        )
        key = _normalize_citation_key(citation.function_name, citation.file_path)
        if key in seen:
            continue
        seen.add(key)
        resolved.append(citation)

    return resolved


def _inline_citation_markers(answer: str) -> list[tuple[str, str]]:
    """Extract function/file pairs referenced inline as `name` in `path`."""
    pattern = re.compile(
        r"`([^`]+)`\s+in\s+`([^`]+)`",
        re.IGNORECASE,
    )
    return [(match.group(1).strip(), match.group(2).strip()) for match in pattern.finditer(answer)]


class LlmAnswerService:
    """Generate natural-language answers via OpenRouter (OpenAI-compatible API)."""

    provider_name = "openrouter"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        app_name: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key or settings.openrouter_api_key
        self._model = model or settings.ask_answer_model or settings.llm_model
        self._base_url = base_url or settings.openrouter_base_url
        self._app_name = app_name or settings.openrouter_app_name
        self._client = client

        if not self._api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is required when ask_provider is 'openrouter'"
            )

    def answer(
        self,
        question: str,
        context: str,
        *,
        repo_path: str | None = None,
        sources: list[dict[str, Any]] | None = None,
    ) -> AnswerResult:
        _ = repo_path
        source_list = list(sources or [])
        prompt = build_llm_answer_prompt(question, context, source_list)
        response_text = call_openrouter_chat(
            user_prompt=prompt,
            api_key=self._api_key,
            model=self._model,
            base_url=self._base_url,
            app_name=self._app_name,
            client=self._client,
        )
        parsed = _parse_answer_json(response_text)
        citations = _resolve_citations(parsed["citations"], source_list)
        if not citations:
            citations = _resolve_citations(
                [
                    {"function_name": name, "file_path": path}
                    for name, path in _inline_citation_markers(parsed["answer"])
                ],
                source_list,
            )
        return AnswerResult(answer=parsed["answer"], citations=tuple(citations))

    def __del__(self) -> None:
        if getattr(self, "_client", None) is not None:
            try:
                self._client.close()
            except Exception:
                pass


def create_answer_service(cfg: Settings | None = None) -> AnswerProvider | None:
    """Return the configured query-time answer provider, if any."""
    from services.cursor_answer_service import CursorAnswerService, create_cursor_answer_service

    cfg = cfg or load_settings()
    provider = cfg.ask_provider.lower()
    if provider in ("openrouter", "deepseek", "llm"):
        provider = "openrouter"
    if provider == "auto":
        cursor_service = create_cursor_answer_service(cfg)
        if cursor_service is not None:
            return cursor_service
        if cfg.openrouter_api_key:
            return LlmAnswerService(
                api_key=cfg.openrouter_api_key,
                model=cfg.ask_answer_model or cfg.llm_model,
            )
        return None
    if provider == "openrouter":
        if not cfg.openrouter_api_key:
            return None
        return LlmAnswerService(
            api_key=cfg.openrouter_api_key,
            model=cfg.ask_answer_model or cfg.llm_model,
        )
    if provider == "cursor":
        return create_cursor_answer_service(cfg)
    return None


def answer_provider_name(service: AnswerProvider | None) -> str | None:
    if service is None:
        return None
    return getattr(service, "provider_name", "cursor")
