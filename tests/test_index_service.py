from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from services import IndexService
from services.summary_service import DocstringSummaryService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_qdrant(stored_hashes: dict | None = None) -> MagicMock:
    """Return a QdrantService mock pre-configured for incremental tests."""
    qdrant = MagicMock()
    qdrant.get_indexed_file_hashes.return_value = stored_hashes or {}
    qdrant.store_batch.return_value = 0
    return qdrant


def _make_embedding(count: int) -> MagicMock:
    embedding = MagicMock()
    embedding.embed_batch.return_value = [[0.0 + i * 0.1] * 384 for i in range(count)]
    return embedding


def _make_sparse(count: int) -> MagicMock:
    from embeddings.sparse_generator import SparseEmbedding

    sparse = MagicMock()
    sparse.embed_batch.return_value = [
        SparseEmbedding(indices=[i + 1], values=[0.5]) for i in range(count)
    ]
    return sparse


# ---------------------------------------------------------------------------
# Full (cold) index
# ---------------------------------------------------------------------------

def test_index_repository_builds_records_and_stores(sample_repo_via_parser: Path):
    """First-time indexing: all 6 functions must be embedded and stored."""
    embedding = _make_embedding(6)
    qdrant = _make_qdrant()
    qdrant.store_batch.return_value = 6

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(6),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser)

    assert result["indexed_count"] == 6
    assert result["skipped_count"] == 0
    assert result["deleted_count"] == 0
    assert result["repo_path"].endswith("sample_repo")

    summaries = embedding.embed_batch.call_args.args[0]
    assert any("validate_jwt" in s for s in summaries)
    assert any("UserService.create_user" in s for s in summaries)

    qdrant.store_batch.assert_called_once()
    records = qdrant.store_batch.call_args.args[0]
    assert records[0].function_name
    assert len(records[0].embedding) == 384
    # new fields must be populated
    assert records[0].file_hash is not None
    assert records[0].repo_path is not None


# ---------------------------------------------------------------------------
# Incremental – nothing changed
# ---------------------------------------------------------------------------

def test_index_repository_skips_unchanged_files(sample_repo_via_parser: Path):
    """Re-indexing with the same hashes must skip all functions, touch Qdrant once."""
    # Build real hashes so the comparison succeeds
    from services.index_service import _compute_file_hash
    from parsers.repository_scanner import RepositoryScanner

    scanner = RepositoryScanner()
    py_files = scanner.scan(sample_repo_via_parser)
    stored = {str(fp): _compute_file_hash(str(fp)) for fp in py_files}

    qdrant = _make_qdrant(stored)
    embedding = _make_embedding(0)

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(6),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser)

    assert result["indexed_count"] == 0
    assert result["skipped_count"] == 6   # all 6 functions skipped
    assert result["deleted_count"] == 0
    embedding.embed_batch.assert_not_called()
    qdrant.store_batch.assert_not_called()


# ---------------------------------------------------------------------------
# Incremental – one file changed
# ---------------------------------------------------------------------------

def test_index_repository_reindexes_only_changed_file(
    sample_repo_via_parser: Path,
    tmp_path: Path,
):
    """When one file hash differs, only that file's functions are re-embedded."""
    from services.index_service import _compute_file_hash
    from parsers.repository_scanner import RepositoryScanner

    scanner = RepositoryScanner()
    py_files = scanner.scan(sample_repo_via_parser)
    stored = {str(fp): _compute_file_hash(str(fp)) for fp in py_files}

    # Tamper with auth.py's stored hash so it looks changed
    auth_file = next(str(fp) for fp in py_files if fp.name == "auth.py")
    stored[auth_file] = "deadbeef"

    qdrant = _make_qdrant(stored)
    # auth.py has 2 functions (validate_jwt, create_token)
    embedding = _make_embedding(2)
    qdrant.store_batch.return_value = 2

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(2),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser)

    assert result["indexed_count"] == 2
    assert result["skipped_count"] == 4   # other 4 functions untouched
    assert result["deleted_count"] == 0
    embedding.embed_batch.assert_called_once()


def test_index_repository_force_reindex_ignores_unchanged_hashes(
    sample_repo_via_parser: Path,
):
    from services.index_service import _compute_file_hash
    from parsers.repository_scanner import RepositoryScanner

    scanner = RepositoryScanner()
    py_files = scanner.scan(sample_repo_via_parser)
    stored = {str(fp): _compute_file_hash(str(fp)) for fp in py_files}

    qdrant = _make_qdrant(stored)
    embedding = _make_embedding(6)
    qdrant.store_batch.return_value = 6

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(6),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser, force_reindex=True)

    assert result["indexed_count"] == 6
    assert result["skipped_count"] == 0
    assert len(result["indexed_files"]) == 3
    embedding.embed_batch.assert_called_once()


# ---------------------------------------------------------------------------
# Incremental – stale file removed
# ---------------------------------------------------------------------------

def test_index_repository_deletes_removed_files(sample_repo_via_parser: Path):
    """Functions from a file that no longer exists must be deleted from Qdrant."""
    from services.index_service import _compute_file_hash
    from parsers.repository_scanner import RepositoryScanner

    scanner = RepositoryScanner()
    py_files = scanner.scan(sample_repo_via_parser)
    stored = {str(fp): _compute_file_hash(str(fp)) for fp in py_files}

    # Pretend a now-deleted file was previously indexed
    ghost_path = str(sample_repo_via_parser / "deleted_module.py")
    stored[ghost_path] = "abc123"

    qdrant = _make_qdrant(stored)
    embedding = _make_embedding(0)

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(6),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser)

    assert result["deleted_count"] == 1
    qdrant.delete_by_file_paths.assert_called_once_with([ghost_path])


def test_index_repository_uses_llm_summaries_when_configured(
    sample_repo_via_parser: Path,
):
    from unittest.mock import MagicMock

    from services.summary_service import FunctionSummaryInput, SummaryService

    class FakeLlmSummary(SummaryService):
        def summarize(self, items: list[FunctionSummaryInput]) -> list[str]:
            return [f"LLM::{item.qualified_name}" for item in items]

    embedding = _make_embedding(6)
    qdrant = _make_qdrant()
    qdrant.store_batch.return_value = 6

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(6),
        qdrant_service=qdrant,
        summary_service=FakeLlmSummary(),
    ).index_repository(sample_repo_via_parser)

    summaries = embedding.embed_batch.call_args.args[0]
    assert all(s.startswith("LLM::") for s in summaries)
    assert result["indexed_count"] == 6


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_repo_via_parser() -> Path:
    return Path(__file__).resolve().parents[1] / "sample_repo"
