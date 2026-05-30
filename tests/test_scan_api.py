from pathlib import Path


def test_scan_sample_repo(client):
    response = client.post("/api/v1/scan", json={"repo_path": "sample_repo"})
    assert response.status_code == 200
    data = response.json()
    assert data["file_count"] == 3
    assert all("sample_repo" in path for path in data["files"])
    assert {Path(path).name for path in data["files"]} == {
        "auth.py",
        "payment_service.py",
        "user_service.py",
    }


def test_scan_missing_repo(client):
    response = client.post("/api/v1/scan", json={"repo_path": "does_not_exist"})
    assert response.status_code == 404
