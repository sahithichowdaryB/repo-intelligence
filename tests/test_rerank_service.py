from unittest.mock import MagicMock, patch

from services.rerank_service import (
    CrossEncoderRerankService,
    NoOpRerankService,
    normalize_rerank_scores,
)
from services.search_text import build_rerank_passage


def test_normalize_rerank_scores_maps_negative_logits_to_unit_interval():
    scores = normalize_rerank_scores([-10.2, -10.55, -10.78])
    assert scores[0] == 1.0
    assert scores[-1] == 0.0
    assert 0 < scores[1] < 1
    assert scores[0] > scores[1] > scores[2]


def test_normalize_rerank_scores_single_candidate():
    assert normalize_rerank_scores([-3.0]) == [1.0]


def test_cross_encoder_rerank_uses_structured_passages():
    model = MagicMock()
    model.predict.return_value = [0.5]

    service = CrossEncoderRerankService(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    service._model = model

    candidate = {
        "id": "auth.py::validate_jwt",
        "function_name": "validate_jwt",
        "summary": "Validate JWT",
        "file_path": "/repo/auth.py",
        "docstring": "Check token.",
        "calls": ["jwt.decode"],
        "score": 0.9,
    }
    service.rerank("jwt", [candidate], top_k=1)

    query, passage = model.predict.call_args.args[0][0]
    assert query == "jwt"
    assert passage == build_rerank_passage(candidate)


def test_cross_encoder_rerank_orders_by_predicted_score():
    model = MagicMock()
    model.predict.return_value = [0.2, 0.9, 0.5]

    service = CrossEncoderRerankService(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    service._model = model

    candidates = [
        {"id": "a", "function_name": "a", "summary": "first", "score": 0.95},
        {"id": "b", "function_name": "b", "summary": "second", "score": 0.80},
        {"id": "c", "function_name": "c", "summary": "third", "score": 0.70},
    ]

    results = service.rerank("jwt validation", candidates, top_k=2)

    assert len(results) == 2
    assert results[0]["id"] == "b"
    assert results[0]["score"] == 1.0
    assert results[0]["rerank_score"] == 0.9
    assert results[0]["retrieval_score"] == 0.80
    assert results[1]["id"] == "c"
    assert results[1]["score"] == 0.4285714285714286
    assert results[1]["rerank_score"] == 0.5
    model.predict.assert_called_once()


@patch("services.rerank_service.load_settings")
def test_rerank_blends_retrieval_when_cross_encoder_scores_are_flat(mock_load):
    cfg = MagicMock()
    cfg.rerank_flat_span_threshold = 0.35
    cfg.rerank_retrieval_blend = 0.65
    mock_load.return_value = cfg

    model = MagicMock()
    model.predict.return_value = [-11.16, -11.268, -11.226]

    service = CrossEncoderRerankService(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    service._model = model

    candidates = [
        {"id": "login", "function_name": "login", "summary": "login", "score": 1.0},
        {
            "id": "get_user",
            "function_name": "UserService.get_user",
            "summary": "get user",
            "score": 0.416,
        },
        {
            "id": "validate_jwt",
            "function_name": "validate_jwt",
            "summary": "jwt",
            "score": 0.533,
        },
    ]

    results = service.rerank("user unable to sign in", candidates, top_k=3)

    assert results[0]["id"] == "login"
    assert results[0]["retrieval_score"] == 1.0


def test_noop_rerank_returns_top_k_slice():
    candidates = [{"id": str(i), "score": 1.0 - i * 0.1} for i in range(5)]
    results = NoOpRerankService().rerank("query", candidates, top_k=3)
    assert len(results) == 3
    assert results[0]["id"] == "0"
