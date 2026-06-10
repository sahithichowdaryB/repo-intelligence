from pathlib import Path
from typing import Any

from services.dependency_graph_service import DependencyGraphService
from services.index_service import IndexService
from services.python_parser import PythonParserService
from services.repo_metadata_service import RepoMetadataService, create_repo_metadata_service


class IngestionService:
    """Parse a repository once, index vectors in Qdrant, and persist the call graph."""

    def __init__(
        self,
        parser: PythonParserService | None = None,
        index_service: IndexService | None = None,
        graph_service: DependencyGraphService | None = None,
        metadata_service: RepoMetadataService | None = None,
    ) -> None:
        self._parser = parser or PythonParserService()
        self._index = index_service or IndexService()
        self._graph = graph_service or DependencyGraphService()
        self._metadata = metadata_service or create_repo_metadata_service()

    def ingest(
        self,
        repo_path: Path | str,
        *,
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        parsed = self._parser.parse_repository(repo_path)
        repo_path_str = parsed["repo_path"]
        self._metadata.mark_started(repo_path_str, "ingest")

        try:
            index_result = self._index.index_from_parsed(
                parsed,
                force_reindex=force_reindex,
                record_metadata=False,
            )
            graph_result = self._graph.build_from_parsed(parsed)
            result = {
                **index_result,
                "node_count": graph_result["node_count"],
                "edge_count": graph_result["edge_count"],
            }
            self._metadata.mark_completed(repo_path_str, "ingest", result)
            return result
        except Exception as exc:
            self._metadata.mark_failed(repo_path_str, str(exc))
            raise
