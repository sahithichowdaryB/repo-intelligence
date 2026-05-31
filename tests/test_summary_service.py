import json
from unittest.mock import MagicMock

import httpx
import pytest

from services.summary_service import (
    DocstringSummaryService,
    FunctionSummaryInput,
    LlmSummaryService,
    _parse_summaries_json,
    build_docstring_summary,
    build_summary_input,
    create_summary_service,
    extract_function_source,
)


def test_build_docstring_summary():
    assert build_docstring_summary("login", "Authenticate user") == "login: Authenticate user"
    assert (
        build_docstring_summary("create", None, class_name="UserService")
        == "UserService.create: Python function"
    )


def test_extract_function_source(sample_repo_auth: str):
    source = extract_function_source(sample_repo_auth, 1, 14)
    assert "def validate_jwt" in source


def test_llm_summary_service_parses_batch_response():
    items = [
        FunctionSummaryInput(
            qualified_name="validate_jwt",
            file_path="/repo/auth.py",
            source="def validate_jwt(): pass",
            docstring=None,
            parameters=[],
            return_type=None,
            calls=[],
        ),
        FunctionSummaryInput(
            qualified_name="create_token",
            file_path="/repo/auth.py",
            source="def create_token(): pass",
            docstring=None,
            parameters=[],
            return_type=None,
            calls=[],
        ),
    ]

    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    mock_response = httpx.Response(
        200,
        request=request,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "summaries": [
                                    "validate_jwt: Validates JWT tokens",
                                    "create_token: Issues new auth tokens",
                                ]
                            }
                        ),
                    }
                }
            ]
        },
    )
    client = MagicMock()
    client.post.return_value = mock_response

    service = LlmSummaryService(api_key="test-key", client=client)
    summaries = service.summarize(items)

    assert summaries == [
        "validate_jwt: Validates JWT tokens",
        "create_token: Issues new auth tokens",
    ]
    client.post.assert_called_once()


def test_llm_summary_service_falls_back_on_api_error():
    items = [
        FunctionSummaryInput(
            qualified_name="login",
            file_path="/repo/auth.py",
            source="def login(): pass",
            docstring="Sign in",
            parameters=[],
            return_type=None,
            calls=[],
        )
    ]

    client = MagicMock()
    client.post.side_effect = httpx.HTTPError("upstream error")

    service = LlmSummaryService(api_key="test-key", client=client)
    summaries = service.summarize(items)

    assert summaries == ["login: Sign in"]


def test_parse_summaries_json_accepts_fenced_payload():
    text = 'Here is the result:\n{"summaries": ["a: does A"]}'
    assert _parse_summaries_json(text, 1) == ["a: does A"]


def test_create_summary_service_uses_llm_for_openrouter_provider(monkeypatch):
    monkeypatch.setattr(
        "services.summary_service.settings.openrouter_api_key",
        "test-key",
    )
    monkeypatch.setattr(
        "services.summary_service.settings.summary_provider",
        "openrouter",
    )
    service = create_summary_service()
    assert isinstance(service, LlmSummaryService)


def test_create_summary_service_defaults_to_docstring_without_key(monkeypatch):
    monkeypatch.setattr(
        "services.summary_service.settings.openrouter_api_key",
        None,
    )
    monkeypatch.setattr(
        "services.summary_service.settings.summary_provider",
        "auto",
    )
    service = create_summary_service()
    assert isinstance(service, DocstringSummaryService)


@pytest.fixture
def sample_repo_auth() -> str:
    from pathlib import Path

    return str(Path(__file__).resolve().parents[1] / "sample_repo" / "auth.py")
