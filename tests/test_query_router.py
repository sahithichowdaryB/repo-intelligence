import pytest

from services.query_router import classify_intent, decide_route


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Where is JWT validated?", "lookup"),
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


def test_decide_route_high_confidence_lookup():
    route = decide_route(
        question="Where is JWT validated?",
        confidence=0.9,
        has_results=True,
        cursor_available=True,
    )
    assert route == "retrieval"


def test_decide_route_low_confidence_uses_cursor():
    route = decide_route(
        question="Where is JWT validated?",
        confidence=0.2,
        has_results=True,
        cursor_available=True,
    )
    assert route == "cursor"


def test_decide_route_reasoning_uses_cursor():
    route = decide_route(
        question="Why does payment retry fail?",
        confidence=0.9,
        has_results=True,
        cursor_available=True,
    )
    assert route == "cursor"


def test_decide_route_prefer_llm():
    route = decide_route(
        question="Where is JWT validated?",
        confidence=0.9,
        has_results=True,
        cursor_available=True,
        prefer_llm=True,
    )
    assert route == "cursor"


def test_decide_route_falls_back_without_cursor():
    route = decide_route(
        question="Why does payment retry fail?",
        confidence=0.9,
        has_results=True,
        cursor_available=False,
    )
    assert route == "retrieval"
