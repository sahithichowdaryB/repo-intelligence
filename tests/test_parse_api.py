def test_parse_sample_repo(client):
    response = client.post("/api/v1/parse", json={"repo_path": "sample_repo"})
    assert response.status_code == 200
    data = response.json()
    assert data["file_count"] == 3
    assert any(
        cls["name"] == "UserService"
        for file_result in data["files"]
        for cls in file_result["classes"]
    )


def test_parse_single_file(client):
    response = client.post(
        "/api/v1/parse",
        json={"file_path": "sample_repo/auth.py"},
    )
    assert response.status_code == 200
    data = response.json()
    assert {fn["name"] for fn in data["functions"]} == {"validate_jwt", "login"}
