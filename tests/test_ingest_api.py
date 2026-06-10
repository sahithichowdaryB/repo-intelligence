from unittest.mock import patch


@patch("backend.api.routes._ingest")
def test_ingest_sample_repo(mock_ingest, client):
    mock_ingest.ingest.return_value = {
        "repo_path": "/repo/sample_repo",
        "indexed_count": 6,
        "skipped_count": 0,
        "deleted_count": 0,
        "indexed_files": ["/repo/sample_repo/auth.py"],
        "skipped_files": [],
        "functions": [{"function_name": "validate_jwt"}],
        "node_count": 6,
        "edge_count": 1,
    }

    response = client.post("/api/v1/ingest", json={"repo_path": "sample_repo"})

    assert response.status_code == 200
    body = response.json()
    assert body["indexed_count"] == 6
    assert body["node_count"] == 6
    assert body["edge_count"] == 1
    mock_ingest.ingest.assert_called_once()
