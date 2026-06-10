import json
from unittest.mock import MagicMock

import httpx

from services.cursor_answer_service import AnswerResult
from services.llm_answer_service import (
    LlmAnswerService,
    _parse_answer_json,
    _resolve_citations,
    build_llm_answer_prompt,
    create_answer_service,
)


def test_build_llm_answer_prompt_includes_context_sources_and_question():
    prompt = build_llm_answer_prompt(
        "Where is JWT validated?",
        "Question: Where is JWT validated?\n\n[1] validate_jwt",
        [
            {
                "function_name": "validate_jwt",
                "file_path": "/repo/auth.py",
            }
        ],
    )
    assert "ONLY the retrieved context" in prompt
    assert "validate_jwt" in prompt
    assert "/repo/auth.py" in prompt
    assert "Where is JWT validated?" in prompt
    assert '"citations"' in prompt


def test_llm_answer_service_parses_answer_and_citations():
    sources = [
        {
            "function_name": "validate_jwt",
            "file_path": "/repo/auth.py",
        }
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
                                "answer": "JWT validation happens in validate_jwt.",
                                "citations": [
                                    {
                                        "function_name": "validate_jwt",
                                        "file_path": "/repo/auth.py",
                                    }
                                ],
                            }
                        ),
                    }
                }
            ]
        },
    )
    client = MagicMock()
    client.post.return_value = mock_response

    service = LlmAnswerService(api_key="test-key", client=client)
    result = service.answer(
        "Where is JWT validated?",
        "context block",
        sources=sources,
    )

    assert isinstance(result, AnswerResult)
    assert "validate_jwt" in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].function_name == "validate_jwt"
    assert result.citations[0].file_path == "/repo/auth.py"
    client.post.assert_called_once()


def test_parse_answer_json_requires_answer_field():
    try:
        _parse_answer_json('{"citations": []}')
        raised = False
    except ValueError as exc:
        raised = True
        assert "answer" in str(exc)
    assert raised


def test_resolve_citations_drops_unknown_sources():
    resolved = _resolve_citations(
        [{"function_name": "missing_fn", "file_path": "/repo/missing.py"}],
        [{"function_name": "validate_jwt", "file_path": "/repo/auth.py"}],
    )
    assert resolved == []


def test_create_answer_service_prefers_cursor_in_auto_mode_when_both_configured():
    from backend.core.config import Settings
    from services.cursor_answer_service import CursorAnswerService

    cfg = Settings(
        ask_provider="auto",
        openrouter_api_key="test-key",
        cursor_api_key="cursor-key",
        ask_cursor_enabled=True,
    )
    service = create_answer_service(cfg)
    assert isinstance(service, CursorAnswerService)


def test_create_answer_service_auto_falls_back_to_openrouter_without_cursor():
    from backend.core.config import Settings

    cfg = Settings(
        ask_provider="auto",
        openrouter_api_key="test-key",
        cursor_api_key=None,
        ask_cursor_enabled=True,
    )
    service = create_answer_service(cfg)
    assert isinstance(service, LlmAnswerService)


def test_create_answer_service_openrouter_without_key_returns_none():
    from backend.core.config import Settings

    cfg = Settings(ask_provider="openrouter", openrouter_api_key=None)
    assert create_answer_service(cfg) is None
