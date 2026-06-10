import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
def use_in_memory_graph_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests run without external services unless explicitly enabled."""
    monkeypatch.setenv("NEO4J_ENABLED", "false")
    monkeypatch.setenv("DATABASE_ENABLED", "false")
    monkeypatch.setenv("REDIS_ENABLED", "false")
