from unittest.mock import patch


@patch("backend.api.routes._index")
def test_index_sample_repo(mock_index, client):
    mock_index.index_repository.return_value = {
        "repo_path": "/repo/sample_repo",
        "indexed_count": 6,
        "functions": [{"function_name": "validate_jwt"}],
    }

    response = client.post("/api/v1/index", json={"repo_path": "sample_repo"})

    assert response.status_code == 200
    assert response.json()["indexed_count"] == 6
