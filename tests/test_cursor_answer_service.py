from unittest.mock import MagicMock, patch

import pytest

from services.cursor_answer_service import (
    AnswerResult,
    CursorAnswerService,
    build_cursor_answer_prompt,
    create_cursor_answer_service,
)


def test_build_cursor_answer_prompt_includes_context_and_question():
    prompt = build_cursor_answer_prompt(
        "Where is JWT validated?",
        "Question: Where is JWT validated?\n\n[1] validate_jwt",
    )
    assert "ONLY the retrieved context" in prompt
    assert "validate_jwt" in prompt
    assert "Where is JWT validated?" in prompt


@patch("cursor_sdk.Client")
@patch("cursor_sdk.Agent")
def test_cursor_answer_service_returns_finished_result(mock_agent, mock_client_cls):
    mock_result = MagicMock()
    mock_result.status = "finished"
    mock_result.result = "JWT validation lives in validate_jwt."
    mock_agent.prompt.return_value = mock_result
    mock_bridge_client = MagicMock()
    mock_client_cls.launch_bridge.return_value.__enter__.return_value = mock_bridge_client

    service = CursorAnswerService(api_key="test-key", model="composer-2.5")
    answer = service.answer(
        "Where is JWT validated?",
        "context block",
        repo_path="/tmp/repo",
    )

    assert isinstance(answer, AnswerResult)
    assert answer.answer == "JWT validation lives in validate_jwt."
    mock_client_cls.launch_bridge.assert_called_once()
    mock_agent.prompt.assert_called_once()
    options = mock_agent.prompt.call_args.args[1]
    assert options.api_key == "test-key"
    assert options.model == "composer-2.5"
    assert str(options.local.cwd).endswith("tmp/repo")
    assert mock_agent.prompt.call_args.kwargs["client"] is mock_bridge_client


@patch("cursor_sdk.Client")
@patch("cursor_sdk.Agent")
def test_cursor_answer_service_raises_on_error_status(mock_agent, mock_client_cls):
    mock_result = MagicMock()
    mock_result.status = "error"
    mock_result.result = None
    mock_agent.prompt.return_value = mock_result
    mock_client_cls.launch_bridge.return_value.__enter__.return_value = MagicMock()

    service = CursorAnswerService(api_key="test-key")
    with pytest.raises(ValueError, match="failed with status"):
        service.answer("question", "context")


def test_create_cursor_answer_service_without_key_returns_none(monkeypatch):
    monkeypatch.setenv("CURSOR_API_KEY", "")
    monkeypatch.setenv("ASK_CURSOR_ENABLED", "true")
    from backend.core.config import load_settings

    cfg = load_settings()
    assert create_cursor_answer_service(cfg) is None
