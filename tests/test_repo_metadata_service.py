import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.db.models import Base, IndexedRepository
from services.repo_metadata_service import RepoMetadataService


@pytest.fixture
def metadata_service(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    from contextlib import contextmanager

    @contextmanager
    def get_test_session():
        session = session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr("services.repo_metadata_service.get_session", get_test_session)
    return RepoMetadataService(enabled=True)


def test_mark_started_and_completed(metadata_service):
    metadata_service.mark_started("/repo/sample", "index")
    metadata_service.mark_completed(
        "/repo/sample",
        "index",
        {"indexed_count": 4, "skipped_count": 2, "deleted_count": 1},
    )

    row = metadata_service.get_repository("/repo/sample")
    assert row is not None
    assert row["status"] == "completed"
    assert row["last_run_type"] == "index"
    assert row["indexed_count"] == 4
    assert row["skipped_count"] == 2
    assert row["deleted_count"] == 1


def test_mark_failed(metadata_service):
    metadata_service.mark_started("/repo/bad", "ingest")
    metadata_service.mark_failed("/repo/bad", "Qdrant unavailable")

    row = metadata_service.get_repository("/repo/bad")
    assert row is not None
    assert row["status"] == "failed"
    assert row["error_message"] == "Qdrant unavailable"


def test_list_repositories(metadata_service):
    metadata_service.mark_started("/repo/a", "index")
    metadata_service.mark_completed("/repo/a", "index", {"indexed_count": 1})
    metadata_service.mark_started("/repo/b", "ingest")
    metadata_service.mark_completed(
        "/repo/b",
        "ingest",
        {"indexed_count": 2, "node_count": 10, "edge_count": 12},
    )

    rows = metadata_service.list_repositories()
    paths = {row["repo_path"] for row in rows}
    assert paths == {"/repo/a", "/repo/b"}

    repo_b = next(row for row in rows if row["repo_path"] == "/repo/b")
    assert repo_b["node_count"] == 10
    assert repo_b["edge_count"] == 12
