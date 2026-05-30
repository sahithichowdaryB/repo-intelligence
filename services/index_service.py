from pathlib import Path
from typing import Any

from models.entities import FunctionVectorRecord
from services.embedding_service import EmbeddingService
from services.python_parser import PythonParserService
from services.qdrant_service import QdrantService


def build_function_summary(
    function_name: str,
    docstring: str | None,
    *,
    class_name: str | None = None,
) -> str:
    qualified_name = f"{class_name}.{function_name}" if class_name else function_name
    description = (docstring or "").strip().split("\n")[0] or "Python function"
    return f"{qualified_name}: {description}"


class IndexService:
    """Parse a repository, embed function summaries, and store them in Qdrant."""

    def __init__(
        self,
        parser: PythonParserService | None = None,
        embedding_service: EmbeddingService | None = None,
        qdrant_service: QdrantService | None = None,
    ) -> None:
        self._parser = parser or PythonParserService()
        self._embedding = embedding_service or EmbeddingService()
        self._qdrant = qdrant_service or QdrantService()

    def index_repository(self, repo_path: Path | str) -> dict[str, Any]:
        parsed = self._parser.parse_repository(repo_path)
        pending = self._collect_functions(parsed)

        if not pending:
            return {
                "repo_path": parsed["repo_path"],
                "indexed_count": 0,
                "functions": [],
            }

        summaries = [item["summary"] for item in pending]
        embeddings = self._embedding.embed_batch(summaries)

        records = [
            FunctionVectorRecord(
                id=item["id"],
                function_name=item["function_name"],
                summary=item["summary"],
                embedding=embedding,
                file_path=item["file_path"],
            )
            for item, embedding in zip(pending, embeddings, strict=True)
        ]

        indexed_count = self._qdrant.store_batch(records)

        return {
            "repo_path": parsed["repo_path"],
            "indexed_count": indexed_count,
            "functions": [
                {
                    "id": record.id,
                    "function_name": record.function_name,
                    "summary": record.summary,
                    "file_path": record.file_path,
                }
                for record in records
            ],
        }

    def _collect_functions(self, parsed: dict[str, Any]) -> list[dict[str, str]]:
        pending: list[dict[str, str]] = []

        for file_result in parsed["files"]:
            file_path = file_result["file"]
            for function in file_result["functions"]:
                pending.append(self._pending_entry(file_path, function))

        return pending

    def _pending_entry(
        self,
        file_path: str,
        function: dict[str, Any],
    ) -> dict[str, str]:
        class_name = function.get("class_name")
        function_name = (
            f"{class_name}.{function['name']}" if class_name else function["name"]
        )
        summary = build_function_summary(
            function["name"],
            function.get("docstring"),
            class_name=class_name,
        )
        record_id = QdrantService.build_record_id(file_path, function_name)

        return {
            "id": record_id,
            "function_name": function_name,
            "summary": summary,
            "file_path": file_path,
        }
