from unittest.mock import MagicMock

import pytest

from services.ask_service import AskService, filter_relevant_sources, format_retrieval_answer
from services.cursor_answer_service import AnswerResult, SourceCitation


def test_format_retrieval_answer_no_results():
    answer = format_retrieval_answer("jwt", [], [])
    assert "No matching code symbols were found" in answer


def test_format_retrieval_answer_lists_sources():
    answer = format_retrieval_answer(
        "jwt",
        [
            {
                "function_name": "validate_jwt",
                "file_path": "/repo/auth.py",
                "summary": "Validates JWT tokens.",
                "score": 0.91,
                "calls": ["jwt.decode"],
            }
        ],
        [],
    )

    assert "validate_jwt" in answer
    assert "/repo/auth.py" in answer
    assert "Validates JWT tokens." in answer
    assert "jwt.decode" in answer


def test_filter_relevant_sources_keeps_top_and_drops_weak_hits():
    results = [
        {"id": "1", "function_name": "retry_payment", "score": 1.0},
        {"id": "2", "function_name": "process_payment", "score": 0.29},
        {"id": "3", "function_name": "login", "score": 0.0},
    ]
    filtered = filter_relevant_sources(results, min_score=0.15)
    names = [item["function_name"] for item in filtered]
    assert names == ["retry_payment", "process_payment"]


def test_ask_service_returns_retrieval_payload():
    search_graph = MagicMock()
    search_graph.search.return_value = {
        "results": [
            {
                "id": "auth.py::validate_jwt",
                "function_name": "validate_jwt",
                "summary": "Validates JWT tokens.",
                "file_path": "/repo/auth.py",
                "score": 0.91,
            }
        ],
        "related": [],
        "graph_expanded": False,
    }
    context_builder = MagicMock()
    context_builder.build.return_value = "Question: jwt\n\nRelevant code context:"

    service = AskService(search_graph=search_graph, context_builder=context_builder)
    payload = service.ask("Where is JWT validated?", top_k=3)

    assert payload["used_llm"] is False
    assert payload["route"] == "retrieval"
    assert payload["intent"] == "lookup"
    assert payload["confidence"] == 0.91
    assert payload["sources"][0]["function_name"] == "validate_jwt"
    assert "validate_jwt" in payload["answer"]
    context_builder.build.assert_called_once()


def test_ask_service_routes_to_llm_for_reasoning():
    search_graph = MagicMock()
    search_graph.search.return_value = {
        "results": [
            {
                "id": "auth.py::login",
                "function_name": "login",
                "summary": "Authenticates users.",
                "file_path": "/repo/auth.py",
                "score": 0.95,
            }
        ],
        "related": [],
        "graph_expanded": False,
    }
    context_builder = MagicMock()
    context_builder.build.return_value = "context"
    answer_service = MagicMock()
    answer_service.answer.return_value = AnswerResult(
        answer="Payment retry fails because max_retries is exceeded.",
        citations=(
            SourceCitation(
                function_name="login",
                file_path="/repo/auth.py",
            ),
        ),
    )
    answer_service.provider_name = "openrouter"

    service = AskService(
        search_graph=search_graph,
        context_builder=context_builder,
        answer_service=answer_service,
    )
    payload = service.ask("Why does payment retry fail?")

    assert payload["used_llm"] is True
    assert payload["route"] == "llm"
    assert payload["llm_provider"] == "openrouter"
    assert payload["intent"] == "reasoning"
    assert payload["citations"][0]["function_name"] == "login"
    answer_service.answer.assert_called_once()


def test_ask_service_falls_back_when_llm_fails():
    search_graph = MagicMock()
    search_graph.search.return_value = {
        "results": [
            {
                "id": "auth.py::login",
                "function_name": "login",
                "summary": "Authenticates users.",
                "file_path": "/repo/auth.py",
                "score": 0.95,
            }
        ],
        "related": [],
        "graph_expanded": False,
    }
    context_builder = MagicMock()
    context_builder.build.return_value = "context"
    answer_service = MagicMock()
    answer_service.answer.side_effect = ValueError("LLM unavailable")

    service = AskService(
        search_graph=search_graph,
        context_builder=context_builder,
        answer_service=answer_service,
    )
    payload = service.ask("Why does payment retry fail?")

    assert payload["used_llm"] is False
    assert payload["route"] == "retrieval"
    assert "login" in payload["answer"]


def test_ask_service_empty_question_raises():
    service = AskService(search_graph=MagicMock(), context_builder=MagicMock())
    with pytest.raises(ValueError, match="Question must not be empty"):
        service.ask("  ")
