from services.neo4j_graph_store import InMemoryGraphStore


def test_in_memory_graph_store_round_trip():
    store = InMemoryGraphStore()
    graph = {
        "repo_path": "/repo",
        "node_count": 1,
        "edge_count": 0,
        "nodes": [
            {
                "id": "/repo/a.py::login",
                "name": "login",
                "qualified_name": "login",
                "class_name": None,
                "file_path": "/repo/a.py",
                "calls": [],
            }
        ],
        "edges": [],
    }
    store.save(graph)
    loaded = store.load("/repo")
    assert loaded is not None
    assert loaded["nodes"][0]["qualified_name"] == "login"
    store.clear("/repo")
    assert store.load("/repo") is None
