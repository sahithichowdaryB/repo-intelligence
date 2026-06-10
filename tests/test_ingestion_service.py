from pathlib import Path
from unittest.mock import MagicMock

from services.ingestion import IngestionService


def test_ingest_parses_once_and_runs_index_and_graph():
    repo_path = Path("/repo/sample_repo")
    parser = MagicMock()
    parser.parse_repository.return_value = {
        "repo_path": str(repo_path),
        "files": [],
    }

    index_service = MagicMock()
    index_service.index_from_parsed.return_value = {
        "repo_path": str(repo_path),
        "indexed_count": 3,
        "skipped_count": 0,
        "deleted_count": 0,
        "indexed_files": ["auth.py"],
        "skipped_files": [],
        "functions": [],
    }

    graph_service = MagicMock()
    graph_service.build_from_parsed.return_value = {
        "repo_path": str(repo_path),
        "node_count": 6,
        "edge_count": 2,
        "nodes": [],
        "edges": [],
    }

    result = IngestionService(
        parser=parser,
        index_service=index_service,
        graph_service=graph_service,
    ).ingest(repo_path)

    parser.parse_repository.assert_called_once_with(repo_path)
    index_service.index_from_parsed.assert_called_once_with(
        parser.parse_repository.return_value,
        force_reindex=False,
        record_metadata=False,
    )
    graph_service.build_from_parsed.assert_called_once_with(
        parser.parse_repository.return_value,
    )
    assert result["indexed_count"] == 3
    assert result["node_count"] == 6
    assert result["edge_count"] == 2
