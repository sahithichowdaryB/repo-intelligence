from pathlib import Path

from services import DependencyGraphService


def test_build_graph_from_sample_repo():
    repo = Path(__file__).resolve().parents[1] / "sample_repo"
    graph = DependencyGraphService().build(repo)

    assert graph["node_count"] == 6
    assert graph["edge_count"] >= 1

    login_node = next(
        node for node in graph["nodes"] if node["qualified_name"] == "login"
    )
    assert login_node["file_path"].endswith("auth.py")

    call_edges = [
        edge
        for edge in graph["edges"]
        if edge["type"] == "calls" and edge["call"] == "validate_jwt"
    ]
    assert len(call_edges) == 1
    assert call_edges[0]["source"].endswith("::login")
    assert call_edges[0]["target"].endswith("::validate_jwt")


def test_get_dependencies_for_login():
    repo = Path(__file__).resolve().parents[1] / "sample_repo"
    service = DependencyGraphService()
    service.build(repo)

    deps = service.get_dependencies(repo, "login")

    assert deps["function"] == "login"
    assert any(target.endswith("::validate_jwt") for target in deps["calls"])
    assert "jwt" in deps["imports"]


def test_get_dependencies_not_found():
    repo = Path(__file__).resolve().parents[1] / "sample_repo"
    service = DependencyGraphService()
    service.build(repo)

    try:
        service.get_dependencies(repo, "does_not_exist")
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "not found" in str(exc).lower()
