from unittest.mock import patch

from models.schemas import SearchResponse


@patch("backend.api.routes._search_graph")
def test_search_api_v1(mock_search_graph, client):
    mock_search_graph.search.return_value = {
        "results": [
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

    response = client.get("/api/v1/search?q=jwt+validation")

    assert response.status_code == 200
    data = SearchResponse.model_validate(response.json())
    assert data.query == "jwt validation"
    assert len(data.results) == 1
    assert data.results[0].function_name == "validate_jwt"
    mock_search_graph.search.assert_called_once_with(
        "jwt validation",
        repo_path=None,
        top_k=10,
        min_score=None,
        expand_graph=False,
        graph_depth=1,
        max_related=20,
    )


@patch("backend.api.routes._search_graph")
def test_search_with_graph_expansion(mock_search_graph, client):
    mock_search_graph.search.return_value = {
        "results": [
            {
                "id": "/repo/auth.py::login",
                "function_name": "login",
                "summary": "login",
                "file_path": "/repo/auth.py",
                "score": 1.0,
                "graph_source": "search",
            },
            {
                "id": "/repo/auth.py::validate_jwt",
                "function_name": "validate_jwt",
                "file_path": "/repo/auth.py",
                "summary": "validate_jwt: Validate JWT",
                "score": 0.72,
                "graph_source": "search",
                "graph_boost": 0.2,
                "graph_seed_id": "/repo/auth.py::login",
            },
        ],
        "related": [],
        "graph_expanded": True,
    }

    response = client.get(
        "/api/v1/search",
        params={
            "q": "sign in",
            "repo_path": "sample_repo",
            "expand_graph": "true",
            "graph_depth": 1,
        },
    )

    assert response.status_code == 200
    data = SearchResponse.model_validate(response.json())
    assert data.graph_expanded is True
    assert data.results[1].function_name == "validate_jwt"
    assert data.results[1].graph_boost == 0.2


def test_search_expand_graph_requires_repo_path(client):
    response = client.get("/api/v1/search?q=jwt&expand_graph=true")
    assert response.status_code == 400
    assert "repo_path" in response.json()["detail"]


def test_search_root_path_removed(client):
    """The old root /search alias must be gone; only /api/v1/search is valid."""
    response = client.get("/search?q=payment")
    assert response.status_code == 404


def test_search_requires_query(client):
    response = client.get("/api/v1/search")
    assert response.status_code == 422


@patch("backend.api.routes._search_graph")
def test_search_with_min_score(mock_search_graph, client):
    mock_search_graph.search.return_value = {
        "results": [],
        "related": [],
        "graph_expanded": False,
    }
    response = client.get("/api/v1/search?q=jwt&min_score=0.3")
    assert response.status_code == 200
    mock_search_graph.search.assert_called_once_with(
        "jwt",
        repo_path=None,
        top_k=10,
        min_score=0.3,
        expand_graph=False,
        graph_depth=1,
        max_related=20,
    )


@patch("backend.api.routes._search_graph")
def test_search_empty_query_400(mock_search_graph, client):
    mock_search_graph.search.side_effect = ValueError("Query must not be empty")
    response = client.get("/api/v1/search?q=%20")
    assert response.status_code == 400
