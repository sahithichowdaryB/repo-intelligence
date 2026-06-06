from pathlib import Path
from typing import Any

from parsers import RepositoryScanner, TreeSitterParser


class PythonParserService:
    """Scan a repository and parse all Python files into structured JSON."""

    def __init__(
        self,
        parser: TreeSitterParser | None = None,
        scanner: RepositoryScanner | None = None,
    ) -> None:
        self._parser = parser or TreeSitterParser()
        self._scanner = scanner or RepositoryScanner()

    def parse_repository(self, repo_path: Path | str) -> dict[str, Any]:
        root = Path(repo_path).expanduser().resolve()
        python_files = [
            path for path in self._scanner.scan(root) if path.suffix == ".py"
        ]
        return self._parser.parse_repository(root, python_files=python_files)

    def parse_file(self, file_path: Path | str) -> dict[str, Any]:
        return self._parser.parse_file(file_path)
