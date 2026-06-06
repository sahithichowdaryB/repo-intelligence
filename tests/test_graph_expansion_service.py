from pathlib import Path
from unittest.mock import MagicMock, patch

from services.graph_expansion_service import GraphExpansionService


def _sample_graph():
    login_id = "/repo/auth.py::login"
    validate_id = "/repo/auth.py::validate_jwt"
    return {
        "repo_path": "/repo",
        "nodes": [
            {
                "id": login_id,
                "name": "login",
                "qualified_name": "login",
                "file_path": "/repo/auth.py",
            },
            {
                "id": validate_id,
                "name": "validate_jwt",
                "qualified_name": "validate_jwt",
                "file_path": "/repo/auth.py",
            },
        ],
        "edges": [
            {
                "source": login_id,
                "target": validate_id,
                "type": "calls",
                "call": "validate_jwt",
            }
        ],
    }


@patch("services.graph_expansion_service.load_settings")
def test_search_with_graph_reranks_results(mock_load):
    cfg = MagicMock()
    cfg.search_graph_depth = 1
    cfg.search_graph_max_related = 20
    cfg.search_graph_candidate_multiplier = 2
    cfg.search_graph_boost_weight = 0.2
    cfg.search_graph_direct_boost_weight = 0.45
    cfg.search_graph_neighbor_factor = 0.8
    cfg.search_graph_distance_decay = 0.7
    cfg.search_graph_orphan_penalty = 0.12
    cfg.search_graph_min_promoted_score = 0.1
    cfg.rerank_max_candidates = 50
    mock_load.return_value = cfg

    login_id = "/repo/auth.py::login"
    validate_id = "/repo/auth.py::validate_jwt"
    get_user_id = "/repo/user_service.py::UserService.get_user"

    search = MagicMock()
    search.search.return_value = [
        {
            "id": login_id,
            "function_name": "login",
            "summary": "login",
            "file_path": "/repo/auth.py",
            "score": 1.0,
        },
        {
            "id": get_user_id,
            "function_name": "UserService.get_user",
            "summary": "get user",
            "file_path": "/repo/user_service.py",
            "score": 0.9,
        },
        {
            "id": validate_id,
            "function_name": "validate_jwt",
            "summary": "jwt",
            "file_path": "/repo/auth.py",
            "score": 0.5,
        },
    ]

    graph_service = MagicMock()
    graph_service.get_graph.return_value = _sample_graph()
    graph_service.expand_neighbors.return_value = [
        {
            "id": validate_id,
            "function_name": "validate_jwt",
            "file_path": "/repo/auth.py",
            "summary": "jwt",
            "relation": "calls",
            "distance": 1,
            "seed_id": login_id,
        }
    ]

    payload = GraphExpansionService(
        search_service=search,
        graph_service=graph_service,
        qdrant_service=MagicMock(),
    ).search(
        "user cannot sign in",
        repo_path=Path("/repo"),
        expand_graph=True,
        top_k=3,
    )

    assert payload["graph_expanded"] is True
    assert payload["results"][0]["id"] == login_id
    assert payload["results"][1]["id"] == validate_id
    assert payload["results"][2]["id"] == get_user_id
    search.search.assert_called_once_with(
        "user cannot sign in",
        top_k=6,
        min_score=None,
    )


def test_search_without_graph_expansion_skips_graph():
    search = MagicMock()
    search.search.return_value = [
        {
            "id": "a",
            "function_name": "a",
            "summary": "a",
            "file_path": "/a.py",
            "score": 1.0,
        }
    ]
    graph_service = MagicMock()

    payload = GraphExpansionService(
        search_service=search,
        graph_service=graph_service,
    ).search("jwt", expand_graph=False, top_k=5)

    assert payload["graph_expanded"] is False
    assert payload["related"] == []
    graph_service.get_graph.assert_not_called()
    search.search.assert_called_once_with("jwt", top_k=5, min_score=None)
