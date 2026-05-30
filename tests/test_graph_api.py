from unittest.mock import patch


@patch("backend.api.routes._graph")
def test_build_graph_api(mock_graph, client):
    mock_graph.build.return_value = {
        "repo_path": "/repo/sample_repo",
        "node_count": 6,
        "edge_count": 1,
        "nodes": [],
        "edges": [],
    }

    response = client.post(
        "/api/v1/graph/build",
        json={"repo_path": "sample_repo"},
    )

    assert response.status_code == 200
    assert response.json()["node_count"] == 6


@patch("backend.api.routes._graph")
def test_dependencies_api(mock_graph, client):
    mock_graph.get_dependencies.return_value = {
        "function": "login",
        "qualified_name": "login",
        "file_path": "/repo/auth.py",
        "class_name": None,
        "calls": ["/repo/auth.py::validate_jwt"],
        "called_by": [],
        "imports": [],
    }

    response = client.get(
        "/api/v1/dependencies?repo_path=sample_repo&function=login"
    )

    assert response.status_code == 200
    assert response.json()["function"] == "login"
    assert len(response.json()["calls"]) == 1
