from pathlib import Path
from typing import Any

from services.index_service import IndexService


class IngestionService:
    """Parse a repository and index function knowledge in Qdrant."""

    def __init__(self, index_service: IndexService | None = None) -> None:
        self._index = index_service or IndexService()

    def ingest(self, repo_path: Path | str) -> dict[str, Any]:
        return self._index.index_repository(repo_path)
