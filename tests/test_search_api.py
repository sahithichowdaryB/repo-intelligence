from unittest.mock import patch

from models.schemas import SearchResponse


@patch("backend.api.routes._search")
def test_search_api_v1(mock_search, client):
    mock_search.search.return_value = [
        {
            "id": "auth.py::validate_jwt",
            "function_name": "validate_jwt",
            "summary": "validate_jwt: Validate JWT token",
            "file_path": "/repo/auth.py",
            "score": 0.92,
        }
    ]

    response = client.get("/api/v1/search?q=jwt+validation")

    assert response.status_code == 200
    data = SearchResponse.model_validate(response.json())
    assert data.query == "jwt validation"
    assert len(data.results) == 1
    assert data.results[0].function_name == "validate_jwt"
    mock_search.search.assert_called_once_with(
        "jwt validation",
        top_k=10,
        min_score=None,
    )


@patch("backend.api.routes._search")
def test_search_root_path(mock_search, client):
    mock_search.search.return_value = []
    response = client.get("/search?q=payment")
    assert response.status_code == 200
    mock_search.search.assert_called_once_with("payment", top_k=10, min_score=None)


def test_search_requires_query(client):
    response = client.get("/search")
    assert response.status_code == 422


@patch("backend.api.routes._search")
def test_search_with_min_score(mock_search, client):
    mock_search.search.return_value = []
    response = client.get("/search?q=jwt&min_score=0.3")
    assert response.status_code == 200
    mock_search.search.assert_called_once_with("jwt", top_k=10, min_score=0.3)


@patch("backend.api.routes._search")
def test_search_empty_query_400(mock_search, client):
    mock_search.search.side_effect = ValueError("Query must not be empty")
    response = client.get("/search?q=%20")
    assert response.status_code == 400
