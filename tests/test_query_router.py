import pytest

from services.query_router import (
    RetrievalSignals,
    RoutingThresholds,
    classify_intent,
    compute_graph_coherence,
    compute_retrieval_signals,
    compute_score_gap,
    decide_route,
    is_retrieval_confident,
)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Where is JWT validated?", "lookup"),
        ("Locate the payment retry handler", "lookup"),
        ("Find callers of retry_payment", "lookup"),
        ("What does validate_jwt do?", "explain"),
        ("Explain the auth flow", "explain"),
        ("Why does payment retry fail?", "reasoning"),
        ("Debug the login bug", "reasoning"),
        ("Refactor auth to use OAuth", "generate"),
        ("Write tests for payment service", "generate"),
    ],
)
def test_classify_intent(question: str, expected: str):
    assert classify_intent(question) == expected


def test_compute_score_gap_with_two_hits():
    results = [{"score": 0.9}, {"score": 0.7}]
    assert compute_score_gap(results) == pytest.approx(0.2)


def test_compute_score_gap_single_hit():
    assert compute_score_gap([{"score": 0.9}]) is None


def test_compute_graph_coherence_without_expansion_is_neutral():
    results = [{"score": 0.9}, {"score": 0.2, "graph_orphan": True}]
    assert compute_graph_coherence(results, graph_expanded=False) == 1.0


def test_compute_graph_coherence_penalizes_orphans():
    results = [
        {"score": 0.9},
        {"score": 0.8},
        {"score": 0.7, "graph_orphan": True},
        {"score": 0.6, "graph_orphan": True},
    ]
    assert compute_graph_coherence(results, graph_expanded=True, top_k=4) == 0.5


def test_compute_retrieval_signals_empty():
    signals = compute_retrieval_signals([])
    assert signals.has_results is False
    assert signals.top_score is None
    assert signals.score_gap is None
    assert signals.graph_coherence == 0.0


def test_is_retrieval_confident_requires_top_score_and_gap():
    thresholds = RoutingThresholds(min_top_score=0.35, min_score_gap=0.08, min_graph_coherence=0.6)
    strong = RetrievalSignals(
        top_score=0.9,
        score_gap=0.25,
        has_results=True,
        graph_coherence=1.0,
    )
    ambiguous = RetrievalSignals(
        top_score=0.9,
        score_gap=0.02,
        has_results=True,
        graph_coherence=1.0,
    )
    assert is_retrieval_confident(strong, thresholds) is True
    assert is_retrieval_confident(ambiguous, thresholds) is False


def test_decide_route_high_confidence_lookup():
    signals = RetrievalSignals(top_score=0.9, score_gap=0.25, has_results=True, graph_coherence=1.0)
    route = decide_route(
        question="Where is JWT validated?",
        signals=signals,
        llm_available=True,
    )
    assert route == "retrieval"


def test_decide_route_low_top_score_uses_llm():
    signals = RetrievalSignals(top_score=0.2, score_gap=0.15, has_results=True, graph_coherence=1.0)
    route = decide_route(
        question="Where is JWT validated?",
        signals=signals,
        llm_available=True,
    )
    assert route == "llm"


def test_decide_route_ambiguous_top_two_uses_llm():
    signals = RetrievalSignals(top_score=0.9, score_gap=0.02, has_results=True, graph_coherence=1.0)
    route = decide_route(
        question="Where is JWT validated?",
        signals=signals,
        llm_available=True,
    )
    assert route == "llm"


def test_decide_route_low_graph_coherence_uses_llm():
    signals = RetrievalSignals(top_score=0.9, score_gap=0.3, has_results=True, graph_coherence=0.25)
    route = decide_route(
        question="Explain validate_jwt",
        signals=signals,
        llm_available=True,
        thresholds=RoutingThresholds(min_graph_coherence=0.6),
    )
    assert route == "llm"


def test_decide_route_reasoning_uses_llm():
    signals = RetrievalSignals(top_score=0.9, score_gap=0.25, has_results=True, graph_coherence=1.0)
    route = decide_route(
        question="Why does payment retry fail?",
        signals=signals,
        llm_available=True,
    )
    assert route == "llm"


def test_decide_route_empty_results_uses_llm():
    signals = RetrievalSignals(top_score=None, score_gap=None, has_results=False, graph_coherence=0.0)
    route = decide_route(
        question="Where is JWT validated?",
        signals=signals,
        llm_available=True,
    )
    assert route == "llm"


def test_decide_route_prefer_llm():
    signals = RetrievalSignals(top_score=0.9, score_gap=0.25, has_results=True, graph_coherence=1.0)
    route = decide_route(
        question="Where is JWT validated?",
        signals=signals,
        llm_available=True,
        prefer_llm=True,
    )
    assert route == "llm"


def test_decide_route_falls_back_without_llm():
    signals = RetrievalSignals(top_score=0.9, score_gap=0.25, has_results=True, graph_coherence=1.0)
    route = decide_route(
        question="Why does payment retry fail?",
        signals=signals,
        llm_available=False,
    )
    assert route == "retrieval"
