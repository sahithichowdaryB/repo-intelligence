from services.graph_ranking import apply_graph_ranking


def test_boosts_graph_connected_hit():
    login_id = "/repo/auth.py::login"
    validate_id = "/repo/auth.py::validate_jwt"
    get_user_id = "/repo/user_service.py::UserService.get_user"

    results = [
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
    neighbors = [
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

    ranked, related = apply_graph_ranking(
        results,
        neighbors,
        top_k=3,
        direct_boost_weight=0.45,
        orphan_penalty=0.12,
    )

    scores = {item["id"]: item["score"] for item in ranked}
    assert scores[validate_id] > 0.5
    assert scores[get_user_id] < 0.9
    assert ranked[0]["id"] == login_id
    assert ranked[1]["id"] == validate_id


def test_promotes_graph_neighbor_into_results():
    login_id = "/repo/auth.py::login"
    validate_id = "/repo/auth.py::validate_jwt"

    results = [
        {
            "id": login_id,
            "function_name": "login",
            "summary": "login",
            "file_path": "/repo/auth.py",
            "score": 0.9,
        }
    ]
    neighbors = [
        {
            "id": validate_id,
            "function_name": "validate_jwt",
            "file_path": "/repo/auth.py",
            "summary": "validate jwt",
            "relation": "calls",
            "distance": 1,
            "seed_id": login_id,
        }
    ]

    ranked, related = apply_graph_ranking(
        results,
        neighbors,
        top_k=2,
        neighbor_factor=0.8,
        min_promoted_score=0.1,
    )

    assert len(ranked) == 2
    assert ranked[0]["id"] == login_id
    assert ranked[1]["id"] == validate_id
    assert ranked[1]["graph_source"] == "graph"
    assert related == []
