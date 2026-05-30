from pathlib import Path

import pytest

from parsers import RepositoryScanner
from services import RepositoryScannerService


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n")
    (tmp_path / "README.md").write_text("# demo\n")

    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("")

    (tmp_path / ".git" / "objects").mkdir(parents=True)
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")

    (tmp_path / "venv" / "lib").mkdir(parents=True)
    (tmp_path / "venv" / "lib" / "site.py").write_text("")

    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "out.txt").write_text("artifact\n")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "bundle.js").write_text("")

    return tmp_path


def test_scan_returns_all_non_ignored_files(sample_repo: Path):
    files = RepositoryScanner().scan(sample_repo)
    relative = {f.relative_to(sample_repo) for f in files}

    assert relative == {
        Path("README.md"),
        Path("src/main.py"),
    }


def test_scan_sorted_deterministic(sample_repo: Path):
    first = RepositoryScanner().scan(sample_repo)
    second = RepositoryScanner().scan(sample_repo)
    assert first == second


def test_scan_missing_path_raises():
    with pytest.raises(FileNotFoundError):
        RepositoryScanner().scan("/does/not/exist/repo")


def test_scan_file_path_raises(tmp_path: Path):
    file_path = tmp_path / "file.txt"
    file_path.write_text("x")
    with pytest.raises(NotADirectoryError):
        RepositoryScanner().scan(file_path)


def test_repository_scanner_service(sample_repo: Path):
    files = RepositoryScannerService().list_files(sample_repo)
    assert len(files) == 2
