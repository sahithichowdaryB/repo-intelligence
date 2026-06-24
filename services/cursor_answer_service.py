"""Answer repository questions via the Cursor SDK."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from backend.core.config import Settings, load_settings, settings


@dataclass(frozen=True)
class SourceCitation:
    function_name: str
    file_path: str


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    citations: tuple[SourceCitation, ...] = ()


def build_cursor_answer_prompt(question: str, context: str) -> str:
    """Build a prompt that constrains Cursor to retrieved context."""
    return f"""You are a codebase assistant for a repository intelligence system.

Answer the user's question using ONLY the retrieved context below.
Do not invent functions, files, or behavior that are not supported by the context.
When relevant, cite function names and file paths from the context.
If the context is insufficient, say what is missing instead of guessing.

Retrieved context:
{context}

Question: {question.strip()}
"""


class AnswerProvider(Protocol):
    def answer(
        self,
        question: str,
        context: str,
        *,
        repo_path: str | None = None,
        sources: list[dict[str, Any]] | None = None,
    ) -> AnswerResult: ...


class CursorAnswerService:
    """One-shot answers through Cursor Agent.prompt (local runtime)."""

    provider_name = "cursor"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self._api_key = api_key or settings.cursor_api_key
        self._model = model or settings.cursor_model

        if not self._api_key:
            raise ValueError(
                "CURSOR_API_KEY is required when Cursor answering is enabled"
            )

    def answer(
        self,
        question: str,
        context: str,
        *,
        repo_path: str | None = None,
        sources: list[dict[str, Any]] | None = None,
    ) -> AnswerResult:
        _ = sources
        from cursor_sdk import Agent, AgentOptions, Client, CursorAgentError, LocalAgentOptions

        prompt = build_cursor_answer_prompt(question, context)
        workspace = (
            str(Path(repo_path).expanduser().resolve())
            if repo_path
            else os.getcwd()
        )
        local = LocalAgentOptions(cwd=workspace)
        options = AgentOptions(
            api_key=self._api_key,
            model=self._model,
            local=local,
        )

        try:
            # Use a dedicated bridge per request. The SDK's process-global default
            # bridge (Agent.prompt without client=) is unreliable inside uvicorn.
            with Client.launch_bridge(workspace=workspace, local=local) as client:
                result = Agent.prompt(prompt, options, client=client)
        except CursorAgentError as exc:
            raise ValueError(f"Cursor agent failed to start: {exc}") from exc

        if result.status != "finished":
            raise ValueError(f"Cursor agent run failed with status: {result.status}")

        text = str(result.result or "").strip()
        if not text:
            raise ValueError("Cursor agent returned an empty answer")
        return AnswerResult(answer=text)


def create_cursor_answer_service(cfg: Settings | None = None) -> AnswerProvider | None:
    """Return a Cursor answer service when configured, else None."""
    cfg = cfg or load_settings()
    if not cfg.ask_cursor_enabled:
        return None
    if not cfg.cursor_api_key:
        return None
    return CursorAnswerService(api_key=cfg.cursor_api_key, model=cfg.cursor_model)
