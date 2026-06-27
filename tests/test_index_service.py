from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from services import IndexService, PythonParserService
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


def _parsed_counts(repo_path: Path) -> dict[str, int]:
    parsed = PythonParserService().parse_repository(repo_path)
    functions = sum(len(file_result["functions"]) for file_result in parsed["files"])
    entry_points = sum(
        len(file_result.get("entry_points") or []) for file_result in parsed["files"]
    )
    imports = sum(len(file_result.get("imports") or []) for file_result in parsed["files"])
    return {
        "files": len(parsed["files"]),
        "functions": functions,
        "entry_points": entry_points,
        "imports": imports,
        "total": functions + entry_points + imports,
    }


def _stored_hashes(repo_path: Path) -> dict[str, str]:
    from services.index_service import _compute_file_hash

    parsed = PythonParserService().parse_repository(repo_path)
    return {
        file_result["file"]: _compute_file_hash(file_result["file"])
        for file_result in parsed["files"]
    }


# ---------------------------------------------------------------------------
# Full (cold) index
# ---------------------------------------------------------------------------

def test_index_repository_builds_records_and_stores(sample_repo_via_parser: Path):
    counts = _parsed_counts(sample_repo_via_parser)
    embedding = _make_embedding(counts["total"])
    qdrant = _make_qdrant()
    qdrant.store_batch.return_value = counts["total"]

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(counts["total"]),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser)

    assert result["indexed_count"] == counts["total"]
    assert result["skipped_count"] == 0
    assert result["deleted_count"] == 0
    assert result["repo_path"].endswith("sample_repo")

    summaries = embedding.embed_batch.call_args.args[0]
    assert any("Entry point" in summary for summary in summaries)
    assert any("imports module" in summary for summary in summaries)

    qdrant.store_batch.assert_called_once()
    records = qdrant.store_batch.call_args.args[0]
    assert records[0].function_name
    assert len(records[0].embedding) == 384
    assert records[0].file_hash is not None
    assert records[0].repo_path is not None


# ---------------------------------------------------------------------------
# Incremental – nothing changed
# ---------------------------------------------------------------------------

def test_index_repository_skips_unchanged_files(sample_repo_via_parser: Path):
    counts = _parsed_counts(sample_repo_via_parser)
    stored = _stored_hashes(sample_repo_via_parser)

    qdrant = _make_qdrant(stored)
    embedding = _make_embedding(0)

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(0),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser)

    assert result["indexed_count"] == 0
    assert result["skipped_count"] == counts["total"]
    assert result["deleted_count"] == 0
    embedding.embed_batch.assert_not_called()
    qdrant.store_batch.assert_not_called()


# ---------------------------------------------------------------------------
# Incremental – one file changed
# ---------------------------------------------------------------------------

def test_index_repository_reindexes_only_changed_file(sample_repo_via_parser: Path):
    counts = _parsed_counts(sample_repo_via_parser)
    stored = _stored_hashes(sample_repo_via_parser)
    changed_file = next(iter(stored))
    stored[changed_file] = "deadbeef"

    qdrant = _make_qdrant(stored)
    embedding = _make_embedding(counts["total"])
    qdrant.store_batch.return_value = counts["total"]

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(counts["total"]),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser)

    assert result["indexed_count"] == counts["total"]
    assert result["skipped_count"] == 0
    assert result["deleted_count"] == 0
    embedding.embed_batch.assert_called_once()


def test_index_repository_force_reindex_ignores_unchanged_hashes(
    sample_repo_via_parser: Path,
):
    counts = _parsed_counts(sample_repo_via_parser)
    stored = _stored_hashes(sample_repo_via_parser)

    qdrant = _make_qdrant(stored)
    embedding = _make_embedding(counts["total"])
    qdrant.store_batch.return_value = counts["total"]

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(counts["total"]),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser, force_reindex=True)

    assert result["indexed_count"] == counts["total"]
    assert result["skipped_count"] == 0
    assert len(result["indexed_files"]) == counts["files"]
    embedding.embed_batch.assert_called_once()


# ---------------------------------------------------------------------------
# Incremental – stale file removed
# ---------------------------------------------------------------------------

def test_index_repository_deletes_removed_files(sample_repo_via_parser: Path):
    stored = _stored_hashes(sample_repo_via_parser)
    ghost_path = str(sample_repo_via_parser / "deleted_module.py")
    stored[ghost_path] = "abc123"

    qdrant = _make_qdrant(stored)
    embedding = _make_embedding(0)

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(0),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser)

    assert result["deleted_count"] == 1
    qdrant.delete_by_file_paths.assert_called_once_with([ghost_path])


def test_index_repository_uses_llm_summaries_when_configured(
    sample_repo_via_parser: Path,
):
    from services.summary_service import FunctionSummaryInput, SummaryService

    counts = _parsed_counts(sample_repo_via_parser)

    class FakeLlmSummary(SummaryService):
        def summarize(self, items: list[FunctionSummaryInput]) -> list[str]:
            return [f"LLM::{item.qualified_name}" for item in items]

    embedding = _make_embedding(counts["total"])
    qdrant = _make_qdrant()
    qdrant.store_batch.return_value = counts["total"]

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(counts["total"]),
        qdrant_service=qdrant,
        summary_service=FakeLlmSummary(),
    ).index_repository(sample_repo_via_parser)

    summaries = embedding.embed_batch.call_args.args[0]
    llm_summaries = [summary for summary in summaries if summary.startswith("LLM::")]
    assert len(llm_summaries) == counts["functions"]
    assert any("Entry point" in summary for summary in summaries)
    assert result["indexed_count"] == counts["total"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_repo_via_parser() -> Path:
    return Path(__file__).resolve().parents[1] / "sample_repo"
