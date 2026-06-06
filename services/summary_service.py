"""Generate function summaries for vector indexing (docstring or LLM)."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from backend.core.config import settings

logger = logging.getLogger(__name__)

_MAX_SOURCE_CHARS = 4000


@dataclass(frozen=True)
class FunctionSummaryInput:
    qualified_name: str
    file_path: str
    source: str
    docstring: str | None
    parameters: list[dict[str, str | None]]
    return_type: str | None
    calls: list[str]


def build_docstring_summary(
    function_name: str,
    docstring: str | None,
    *,
    class_name: str | None = None,
) -> str:
    qualified_name = f"{class_name}.{function_name}" if class_name else function_name
    description = (docstring or "").strip().split("\n")[0] or "Python function"
    return f"{qualified_name}: {description}"


def extract_function_source(
    file_path: str,
    line_start: int,
    line_end: int,
) -> str:
    path = Path(file_path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""

    start = max(0, line_start - 1)
    end = min(len(lines), line_end)
    snippet = "\n".join(lines[start:end])
    if len(snippet) > _MAX_SOURCE_CHARS:
        return snippet[:_MAX_SOURCE_CHARS] + "\n# ... truncated"
    return snippet


def build_summary_input(file_path: str, function: dict[str, Any]) -> FunctionSummaryInput:
    class_name = function.get("class_name")
    name = function["name"]
    qualified_name = f"{class_name}.{name}" if class_name else name
    return FunctionSummaryInput(
        qualified_name=qualified_name,
        file_path=file_path,
        source=extract_function_source(
            file_path,
            function["line_start"],
            function["line_end"],
        ),
        docstring=function.get("docstring"),
        parameters=function.get("parameters") or [],
        calls=function.get("calls") or [],
        return_type=function.get("return_type"),
    )


class SummaryService(ABC):
    @abstractmethod
    def summarize(self, items: list[FunctionSummaryInput]) -> list[str]:
        """Return one summary string per input, in the same order."""


def _split_qualified_name(qualified_name: str) -> tuple[str | None, str]:
    if "." in qualified_name:
        class_name, function_name = qualified_name.rsplit(".", 1)
        return class_name, function_name
    return None, qualified_name


class DocstringSummaryService(SummaryService):
    def summarize(self, items: list[FunctionSummaryInput]) -> list[str]:
        summaries: list[str] = []
        for item in items:
            class_name, function_name = _split_qualified_name(item.qualified_name)
            summaries.append(
                build_docstring_summary(
                    function_name,
                    item.docstring,
                    class_name=class_name,
                )
            )
        return summaries


class LlmSummaryService(SummaryService):
    """Generate search-oriented summaries via OpenRouter (OpenAI-compatible API)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        app_name: str | None = None,
        batch_size: int | None = None,
        fallback: SummaryService | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key or settings.openrouter_api_key
        self._model = model or settings.llm_model
        self._base_url = (base_url or settings.openrouter_base_url).rstrip("/")
        self._app_name = app_name or settings.openrouter_app_name
        self._batch_size = batch_size or settings.llm_summary_batch_size
        self._fallback = fallback or DocstringSummaryService()
        self._client = client

        if not self._api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is required when summary_provider is 'llm'"
            )

    def summarize(self, items: list[FunctionSummaryInput]) -> list[str]:
        if not items:
            return []

        summaries: list[str] = []
        for offset in range(0, len(items), self._batch_size):
            chunk = items[offset : offset + self._batch_size]
            try:
                summaries.extend(self._summarize_chunk(chunk))
            except Exception as exc:
                logger.warning(
                    "LLM summary failed for batch at offset %s: %s; using docstring fallback",
                    offset,
                    exc,
                )
                summaries.extend(self._fallback.summarize(chunk))
        return summaries

    def _summarize_chunk(self, chunk: list[FunctionSummaryInput]) -> list[str]:
        prompt = _build_batch_prompt(chunk)
        response_text = self._call_openrouter(prompt)
        parsed = _parse_summaries_json(response_text, len(chunk))
        return parsed

    def _call_openrouter(self, user_prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/repo-intelligence",
            "X-Title": self._app_name,
        }
        body = {
            "model": self._model,
            "max_tokens": 1024,
            "temperature": 0,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        url = f"{self._base_url}/chat/completions"

        if self._client is not None:
            response = self._client.post(url, headers=headers, json=body)
        else:
            with httpx.Client(timeout=settings.llm_timeout) as client:
                response = client.post(url, headers=headers, json=body)

        if response.status_code >= 400:
            response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("OpenRouter response missing choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not content or not str(content).strip():
            raise ValueError("OpenRouter response missing message content")
        return str(content).strip()

    def __del__(self) -> None:
        if getattr(self, "_client", None) is not None:
            try:
                self._client.close()
            except Exception:
                pass


def _build_batch_prompt(chunk: list[FunctionSummaryInput]) -> str:
    blocks: list[str] = []
    for index, item in enumerate(chunk, start=1):
        param_str = ", ".join(
            f"{p['name']}: {p.get('type') or 'Any'}" for p in item.parameters
        )
        calls_str = ", ".join(item.calls) if item.calls else "none"
        doc = (item.docstring or "").strip() or "(none)"
        blocks.append(
            f"""### Function {index}
Name: {item.qualified_name}
File: {item.file_path}
Parameters: {param_str or "none"}
Return type: {item.return_type or "unknown"}
Calls: {calls_str}
Docstring: {doc}
Source:
```python
{item.source or "# source unavailable"}
```"""
        )

    functions_block = "\n\n".join(blocks)
    return f"""
You are building semantic search summaries for a repository intelligence system.

Generate a retrieval-oriented summary for each function.

Requirements:
- Start with the qualified function name.
- Explain the primary purpose of the function.
- Mention important parameters if they are relevant.
- Mention return values if important.
- Mention significant called functions when they help explain behavior.
- Include domain concepts such as authentication, JWT, payment, retry, caching, database access, validation, etc.
- Focus on what the function accomplishes rather than implementation details.

Write 1-3 concise sentences (maximum 160 characters).

Examples:

auth.login:
Authenticates a user using username and password, retrieves user information from the database, validates credentials, and returns a JWT token.

payment.retry_payment:
Retries failed payment transactions, checks retry limits, invokes payment gateway services, and updates payment status.

Return ONLY valid JSON with this exact shape:

{{"summaries": ["summary for function 1", "summary for function 2", ...]}}

The summaries array MUST have exactly {len(chunk)} entries in the same order as the functions.

{functions_block}
"""

def _parse_summaries_json(text: str, expected_count: int) -> list[str]:
    payload = _extract_json_object(text)
    summaries = payload.get("summaries")
    if not isinstance(summaries, list):
        raise ValueError("LLM response missing 'summaries' array")

    cleaned = [str(s).strip() for s in summaries if str(s).strip()]
    if len(cleaned) != expected_count:
        raise ValueError(
            f"Expected {expected_count} summaries, got {len(cleaned)}"
        )
    return cleaned


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in LLM response")
    return json.loads(match.group(0))


def create_summary_service() -> SummaryService:
    provider = settings.summary_provider.lower()
    if provider in ("openrouter", "deepseek"):
        provider = "llm"
    if provider == "auto":
        provider = "llm" if settings.openrouter_api_key else "docstring"
    if provider == "llm":
        return LlmSummaryService()
    return DocstringSummaryService()
