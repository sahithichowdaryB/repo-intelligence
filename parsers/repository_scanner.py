import os
from pathlib import Path

DEFAULT_IGNORE_DIRS = frozenset(
    {
        "node_modules",
        ".git",
        "venv",
        "build",
        "dist",
    }
)


class RepositoryScanner:
    """Walk a repository and collect all file paths, skipping common artifact dirs."""

    def __init__(self, ignore_dirs: frozenset[str] | None = None) -> None:
        self._ignore_dirs = ignore_dirs or DEFAULT_IGNORE_DIRS

    def scan(self, repo_path: Path | str) -> list[Path]:
        root = Path(repo_path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Repository path does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Repository path is not a directory: {root}")

        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            dirnames[:] = sorted(
                name for name in dirnames if name not in self._ignore_dirs
            )
            current_dir = Path(dirpath)
            for filename in sorted(filenames):
                file_path = (current_dir / filename).resolve()
                if file_path.is_file():
                    files.append(file_path)

        return sorted(files)
