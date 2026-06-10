import hashlib
from pathlib import Path
from typing import Any

from models.entities import FunctionVectorRecord
from services.embedding_service import EmbeddingService
from services.python_parser import PythonParserService
from services.qdrant_service import QdrantService
from services.search_text import build_sparse_index_text, first_docstring_line
from services.sparse_embedding_service import SparseEmbeddingService
from services.repo_metadata_service import RepoMetadataService, create_repo_metadata_service
from services.summary_service import (
    SummaryService,
    build_summary_input,
    create_summary_service,
)


def _compute_file_hash(file_path: str) -> str:
    """Return the MD5 hex-digest of *file_path* contents."""
    md5 = hashlib.md5()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            md5.update(chunk)
    return md5.hexdigest()


class IndexService:
    """Parse a repository, embed function summaries, and store them in Qdrant.

    On subsequent calls for the same repository only files whose content has
    changed (detected via MD5 hash) are re-embedded and re-upserted.  Functions
    belonging to files that have been deleted are removed from the index.
    """

    def __init__(
        self,
        parser: PythonParserService | None = None,
        embedding_service: EmbeddingService | None = None,
        sparse_embedding_service: SparseEmbeddingService | None = None,
        qdrant_service: QdrantService | None = None,
        summary_service: SummaryService | None = None,
        metadata_service: RepoMetadataService | None = None,
    ) -> None:
        self._parser = parser or PythonParserService()
        self._embedding = embedding_service or EmbeddingService()
        self._sparse = sparse_embedding_service or SparseEmbeddingService()
        self._qdrant = qdrant_service or QdrantService()
        self._summary = summary_service or create_summary_service()
        self._metadata = metadata_service or create_repo_metadata_service()

    def index_repository(
        self,
        repo_path: Path | str,
        *,
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        parsed = self._parser.parse_repository(Path(repo_path))
        return self.index_from_parsed(parsed, force_reindex=force_reindex)

    def index_from_parsed(
        self,
        parsed: dict[str, Any],
        *,
        force_reindex: bool = False,
        record_metadata: bool = True,
    ) -> dict[str, Any]:
        repo_path_str = parsed["repo_path"]
        if record_metadata:
            self._metadata.mark_started(repo_path_str, "index")

        try:
            result = self._index_from_parsed(parsed, force_reindex=force_reindex)
            if record_metadata:
                self._metadata.mark_completed(repo_path_str, "index", result)
            return result
        except Exception as exc:
            if record_metadata:
                self._metadata.mark_failed(repo_path_str, str(exc))
            raise

    def _index_from_parsed(
        self,
        parsed: dict[str, Any],
        *,
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        repo_path_str = parsed["repo_path"]

        stored_hashes: dict[str, str] = self._qdrant.get_indexed_file_hashes(repo_path_str)

        current_file_hashes: dict[str, str] = {}
        for file_result in parsed["files"]:
            fp = file_result["file"]
            try:
                current_file_hashes[fp] = _compute_file_hash(fp)
            except OSError:
                current_file_hashes[fp] = ""

        current_files = set(current_file_hashes.keys())
        stale_files = [fp for fp in stored_hashes if fp not in current_files]
        if stale_files:
            self._qdrant.delete_by_file_paths(stale_files)

        pending: list[dict[str, Any]] = []
        skipped_count = 0
        indexed_files: list[str] = []
        skipped_files: list[str] = []

        for file_result in parsed["files"]:
            fp = file_result["file"]
            current_hash = current_file_hashes[fp]
            unchanged = stored_hashes.get(fp) == current_hash
            if not force_reindex and unchanged:
                skipped_count += len(file_result["functions"])
                skipped_files.append(fp)
                continue
            indexed_files.append(fp)
            for function in file_result["functions"]:
                pending.append(
                    self._pending_entry(fp, function, current_hash, repo_path_str)
                )

        indexed_count = 0
        records: list[FunctionVectorRecord] = []

        if pending:
            summary_inputs = [
                build_summary_input(item["file_path"], item["function"])
                for item in pending
            ]
            summaries = self._summary.summarize(summary_inputs)
            for item, summary in zip(pending, summaries, strict=True):
                item["summary"] = summary

            summaries_for_embed = [item["summary"] for item in pending]
            embeddings = self._embedding.embed_batch(summaries_for_embed)
            sparse_texts = [
                build_sparse_index_text(
                    item["function_name"],
                    item["summary"],
                    file_path=item["file_path"],
                    docstring=item["function"].get("docstring"),
                    calls=item["function"].get("calls"),
                    parameters=item["function"].get("parameters"),
                    return_type=item["function"].get("return_type"),
                )
                for item in pending
            ]
            sparse_embeddings = self._sparse.embed_batch(sparse_texts)
            records = [
                FunctionVectorRecord(
                    id=item["id"],
                    function_name=item["function_name"],
                    summary=item["summary"],
                    embedding=embedding,
                    sparse_indices=sparse.indices,
                    sparse_values=sparse.values,
                    file_path=item["file_path"],
                    docstring=first_docstring_line(item["function"].get("docstring")),
                    calls=(item["function"].get("calls") or [])[:20],
                    file_hash=item["file_hash"],
                    repo_path=item["repo_path"],
                    line_start=item["function"].get("line_start"),
                    line_end=item["function"].get("line_end"),
                )
                for item, embedding, sparse in zip(
                    pending, embeddings, sparse_embeddings, strict=True
                )
            ]
            indexed_count = self._qdrant.store_batch(records)

        result = {
            "repo_path": repo_path_str,
            "indexed_count": indexed_count,
            "skipped_count": skipped_count,
            "deleted_count": len(stale_files),
            "indexed_files": indexed_files,
            "skipped_files": skipped_files,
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
        return result

    def _pending_entry(
        self,
        file_path: str,
        function: dict[str, Any],
        file_hash: str,
        repo_path: str,
    ) -> dict[str, Any]:
        class_name = function.get("class_name")
        function_name = (
            f"{class_name}.{function['name']}" if class_name else function["name"]
        )
        record_id = QdrantService.build_record_id(file_path, function_name)

        return {
            "id": record_id,
            "function_name": function_name,
            "function": function,
            "file_path": file_path,
            "file_hash": file_hash,
            "repo_path": repo_path,
        }
