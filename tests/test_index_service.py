from pathlib import Path
from unittest.mock import MagicMock

import pytest

from services import IndexService


def test_index_repository_builds_records_and_stores(sample_repo_via_parser: Path):
    embedding = MagicMock()
    embedding.embed_batch.return_value = [[0.0] * 384, [0.1] * 384, [0.2] * 384, [0.3] * 384, [0.4] * 384, [0.5] * 384]

    qdrant = MagicMock()
    qdrant.store_batch.return_value = 6

    result = IndexService(
        embedding_service=embedding,
        qdrant_service=qdrant,
    ).index_repository(sample_repo_via_parser)

    assert result["indexed_count"] == 6
    assert result["repo_path"].endswith("sample_repo")
    summaries = embedding.embed_batch.call_args.args[0]
    assert any("validate_jwt" in summary for summary in summaries)
    assert any("UserService.create_user" in summary for summary in summaries)
    qdrant.store_batch.assert_called_once()
    records = qdrant.store_batch.call_args.args[0]
    assert records[0].function_name
    assert len(records[0].embedding) == 384


@pytest.fixture
def sample_repo_via_parser() -> Path:
    return Path(__file__).resolve().parents[1] / "sample_repo"
