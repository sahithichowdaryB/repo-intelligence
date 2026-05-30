from pathlib import Path

from parsers import RepositoryScanner


class RepositoryScannerService:
    """List all files in a repository, excluding common build and dependency directories."""

    def __init__(self, scanner: RepositoryScanner | None = None) -> None:
        self._scanner = scanner or RepositoryScanner()

    def list_files(self, repo_path: Path | str) -> list[Path]:
        return self._scanner.scan(repo_path)
