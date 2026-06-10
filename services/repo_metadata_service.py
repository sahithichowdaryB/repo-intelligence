"""Persist repository index/ingest metadata in PostgreSQL."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from backend.core.config import Settings, load_settings
from backend.db.models import IndexedRepository
from backend.db.session import get_session

logger = logging.getLogger(__name__)


class RepoMetadataService:
    """Track indexed repositories, last run, and status."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled

    def mark_started(self, repo_path: str, run_type: str) -> None:
        if not self._enabled:
            return
        try:
            with get_session() as session:
                row = self._get_or_create(session, repo_path)
                row.status = "indexing"
                row.last_run_type = run_type
                row.error_message = None
                row.updated_at = datetime.now(UTC)
        except Exception as exc:
            logger.warning("Failed to record index start for %s: %s", repo_path, exc)

    def mark_completed(self, repo_path: str, run_type: str, result: dict[str, Any]) -> None:
        if not self._enabled:
            return
        try:
            with get_session() as session:
                row = self._get_or_create(session, repo_path)
                row.status = "completed"
                row.last_run_type = run_type
                row.last_run_at = datetime.now(UTC)
                row.indexed_count = int(result.get("indexed_count") or 0)
                row.skipped_count = int(result.get("skipped_count") or 0)
                row.deleted_count = int(result.get("deleted_count") or 0)
                if "node_count" in result:
                    row.node_count = int(result.get("node_count") or 0)
                if "edge_count" in result:
                    row.edge_count = int(result.get("edge_count") or 0)
                row.error_message = None
                row.updated_at = datetime.now(UTC)
        except Exception as exc:
            logger.warning("Failed to record index completion for %s: %s", repo_path, exc)

    def mark_failed(self, repo_path: str, error: str) -> None:
        if not self._enabled:
            return
        try:
            with get_session() as session:
                row = self._get_or_create(session, repo_path)
                row.status = "failed"
                row.error_message = error[:4000]
                row.last_run_at = datetime.now(UTC)
                row.updated_at = datetime.now(UTC)
        except Exception as exc:
            logger.warning("Failed to record index failure for %s: %s", repo_path, exc)

    def list_repositories(self) -> list[dict[str, Any]]:
        if not self._enabled:
            return []
        try:
            with get_session() as session:
                rows = session.query(IndexedRepository).order_by(
                    IndexedRepository.updated_at.desc()
                )
                return [self._to_dict(row) for row in rows]
        except Exception as exc:
            logger.warning("Failed to list indexed repositories: %s", exc)
            return []

    def get_repository(self, repo_path: str) -> dict[str, Any] | None:
        if not self._enabled:
            return None
        try:
            with get_session() as session:
                row = (
                    session.query(IndexedRepository)
                    .filter(IndexedRepository.repo_path == repo_path)
                    .one_or_none()
                )
                return self._to_dict(row) if row else None
        except Exception as exc:
            logger.warning("Failed to get repository metadata for %s: %s", repo_path, exc)
            return None

    @staticmethod
    def _get_or_create(session, repo_path: str) -> IndexedRepository:
        row = (
            session.query(IndexedRepository)
            .filter(IndexedRepository.repo_path == repo_path)
            .one_or_none()
        )
        if row is None:
            row = IndexedRepository(repo_path=repo_path, status="pending")
            session.add(row)
            session.flush()
        return row

    @staticmethod
    def _to_dict(row: IndexedRepository) -> dict[str, Any]:
        return {
            "repo_path": row.repo_path,
            "status": row.status,
            "last_run_at": row.last_run_at.isoformat() if row.last_run_at else None,
            "last_run_type": row.last_run_type,
            "indexed_count": row.indexed_count,
            "skipped_count": row.skipped_count,
            "deleted_count": row.deleted_count,
            "node_count": row.node_count,
            "edge_count": row.edge_count,
            "error_message": row.error_message,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }


class NoOpRepoMetadataService(RepoMetadataService):
    """Disabled metadata store for tests and offline mode."""

    def __init__(self) -> None:
        super().__init__(enabled=False)


def create_repo_metadata_service(cfg: Settings | None = None) -> RepoMetadataService:
    settings = cfg or load_settings()
    if not settings.database_enabled:
        return NoOpRepoMetadataService()
    return RepoMetadataService(enabled=True)
