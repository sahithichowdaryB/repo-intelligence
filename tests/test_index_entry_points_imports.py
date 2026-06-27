from pathlib import Path
from unittest.mock import MagicMock

import pytest

from services import IndexService, PythonParserService
from services.index_service import _file_record_count
from services.summary_service import DocstringSummaryService


def _make_qdrant(stored_hashes: dict | None = None) -> MagicMock:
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


def test_index_repository_indexes_entry_points_and_imports(sample_repo_via_parser: Path):
    counts = _parsed_counts(sample_repo_via_parser)
    assert counts["entry_points"] >= 1
    assert counts["imports"] >= 1

    qdrant = _make_qdrant()
    qdrant.store_batch.return_value = counts["total"]
    embedding = _make_embedding(counts["total"])

    result = IndexService(
        embedding_service=embedding,
        sparse_embedding_service=_make_sparse(counts["total"]),
        qdrant_service=qdrant,
        summary_service=DocstringSummaryService(),
    ).index_repository(sample_repo_via_parser)

    assert result["indexed_count"] == counts["total"]
    records = qdrant.store_batch.call_args.args[0]
    record_types = {record.record_type for record in records}
    assert record_types == {"function", "entry_point", "import"}

    entry_records = [record for record in records if record.record_type == "entry_point"]
    import_records = [record for record in records if record.record_type == "import"]
    assert len(entry_records) == counts["entry_points"]
    assert len(import_records) == counts["imports"]
    assert entry_records[0].function_name == "__entry_point__"
    assert "Entry point" in entry_records[0].summary
    assert import_records[0].function_name.startswith("import:")
    assert import_records[0].import_module


def test_file_record_count_counts_all_symbol_types():
    file_result = {
        "functions": [{"name": "a"}, {"name": "b"}],
        "entry_points": [{"line_start": 1}],
        "imports": ["os", "jwt"],
    }
    assert _file_record_count(file_result) == 5


@pytest.fixture
def sample_repo_via_parser() -> Path:
    return Path(__file__).resolve().parents[1] / "sample_repo"
