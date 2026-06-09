from unittest.mock import patch

from models.schemas import QueryResponse


@patch("backend.api.routes._get_ask")
def test_ask_api_returns_retrieval_answer(mock_get_ask, client):
    mock_get_ask.return_value.ask.return_value = {
        "question": "Where is JWT validated?",
        "answer": "Relevant functions for: Where is JWT validated?\n\n1. validate_jwt",
        "context": "Question: Where is JWT validated?",
        "used_llm": False,
        "route": "retrieval",
        "intent": "lookup",
        "confidence": 0.92,
        "sources": [
            {
                "id": "auth.py::validate_jwt",
                "function_name": "validate_jwt",
                "summary": "validate_jwt: Validate JWT token",
                "file_path": "/repo/auth.py",
                "score": 0.92,
            }
        ],
        "related": [],
        "graph_expanded": False,
    }

    response = client.post(
        "/api/v1/ask",
        json={"question": "Where is JWT validated?", "top_k": 3},
    )

    assert response.status_code == 200
    data = QueryResponse.model_validate(response.json())
    assert data.used_llm is False
    assert data.route == "retrieval"
    assert data.intent == "lookup"
    assert data.confidence == 0.92
    assert data.sources[0].function_name == "validate_jwt"
    assert "validate_jwt" in data.answer


@patch("backend.api.routes._get_ask")
def test_ask_api_expand_graph_requires_repo_path(mock_get_ask, client):
    response = client.post(
        "/api/v1/ask",
        json={"question": "auth flow", "expand_graph": True},
    )

    assert response.status_code == 400
    assert "repo_path is required" in response.json()["detail"]
    mock_get_ask.assert_not_called()


@patch("backend.api.routes._get_ask")
def test_ask_api_empty_question_400(mock_get_ask, client):
    mock_get_ask.return_value.ask.side_effect = ValueError("Question must not be empty")

    response = client.post("/api/v1/ask", json={"question": "   "})

    assert response.status_code == 400
