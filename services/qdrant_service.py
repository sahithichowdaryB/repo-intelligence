import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    PointStruct,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from backend.core.config import settings
from embeddings import EmbeddingGenerator
from models.entities import FunctionVectorRecord

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
VECTOR_SIZE = EmbeddingGenerator.EMBEDDING_DIMENSION


class QdrantService:
    """Store and search function vectors in Qdrant (dense + sparse hybrid)."""

    def __init__(
        self,
        url: str | None = None,
        collection_name: str | None = None,
        client: QdrantClient | None = None,
        *,
        hybrid_search: bool | None = None,
    ) -> None:
        self._url = url or settings.qdrant_url
        self._collection = collection_name or settings.qdrant_collection_name
        self._client = client or QdrantClient(
            url=self._url,
            check_compatibility=False,
            timeout=settings.qdrant_timeout,
        )
        self._hybrid = (
            hybrid_search if hybrid_search is not None else settings.hybrid_search_enabled
        )

    def ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection):
            info = self._client.get_collection(self._collection)
            if self._collection_is_compatible(info):
                return
            self._client.delete_collection(self._collection)

        if self._hybrid:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    DENSE_VECTOR_NAME: VectorParams(
                        size=VECTOR_SIZE,
                        distance=Distance.COSINE,
                    ),
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: SparseVectorParams(),
                },
            )
        else:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )

    def store(self, record: FunctionVectorRecord) -> str:
        self._validate_record(record)
        self.ensure_collection()

        point_id = self._to_point_id(record.id)
        self._client.upsert(
            collection_name=self._collection,
            points=[self._to_point(record, point_id)],
        )
        return point_id

    def store_batch(self, records: list[FunctionVectorRecord]) -> int:
        if not records:
            return 0

        for record in records:
            self._validate_record(record)

        self.ensure_collection()
        points = [self._to_point(record, self._to_point_id(record.id)) for record in records]
        self._client.upsert(collection_name=self._collection, points=points)
        return len(points)

    def get_indexed_file_hashes(self, repo_path: str) -> dict[str, str]:
        """Return {file_path: file_hash} for every function already stored for *repo_path*."""
        if not self._client.collection_exists(self._collection):
            return {}

        hashes: dict[str, str] = {}
        offset = None
        while True:
            result, next_offset = self._client.scroll(
                collection_name=self._collection,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="repo_path",
                            match=MatchValue(value=repo_path),
                        )
                    ]
                ),
                with_payload=True,
                with_vectors=False,
                limit=256,
                offset=offset,
            )
            for point in result:
                payload = point.payload or {}
                fp = payload.get("file_path")
                fh = payload.get("file_hash")
                if fp and fh:
                    hashes[fp] = fh
            if next_offset is None:
                break
            offset = next_offset
        return hashes

    def delete_by_file_paths(self, file_paths: list[str]) -> None:
        """Delete all indexed functions whose *file_path* is in *file_paths*."""
        if not file_paths or not self._client.collection_exists(self._collection):
            return
        self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="file_path",
                            match=MatchAny(any=file_paths),
                        )
                    ]
                )
            ),
        )

    def get(self, record_id: str) -> FunctionVectorRecord | None:
        if not self._client.collection_exists(self._collection):
            return None

        point_id = self._to_point_id(record_id)
        points = self._client.retrieve(
            collection_name=self._collection,
            ids=[point_id],
            with_vectors=True,
        )
        if not points:
            return None
        return self._from_point(points[0])

    def search(
        self,
        dense_embedding: list[float],
        sparse_indices: list[int] | None = None,
        sparse_values: list[float] | None = None,
        *,
        limit: int = 10,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        self._validate_dense_embedding(dense_embedding)
        if not self._client.collection_exists(self._collection):
            return []

        use_hybrid = self._hybrid and sparse_indices and sparse_values
        prefetch_limit = max(limit * settings.hybrid_prefetch_multiplier, limit)

        if use_hybrid:
            response = self._client.query_points(
                collection_name=self._collection,
                prefetch=[
                    Prefetch(
                        query=dense_embedding,
                        using=DENSE_VECTOR_NAME,
                        limit=prefetch_limit,
                    ),
                    Prefetch(
                        query=SparseVector(
                            indices=sparse_indices,
                            values=sparse_values,
                        ),
                        using=SPARSE_VECTOR_NAME,
                        limit=prefetch_limit,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=limit,
                with_payload=True,
                score_threshold=min_score,
            )
        else:
            response = self._client.query_points(
                collection_name=self._collection,
                query=dense_embedding,
                using=DENSE_VECTOR_NAME if self._hybrid else None,
                limit=limit,
                with_payload=True,
                score_threshold=min_score,
            )

        return self._format_hits(response.points, min_score)

    @staticmethod
    def build_record_id(file_path: str, symbol_name: str) -> str:
        return f"{file_path}::{symbol_name}"

    @staticmethod
    def build_entry_point_record_id(file_path: str, line_start: int) -> str:
        return f"{file_path}::__entry_point__::{line_start}"

    @staticmethod
    def build_import_record_id(file_path: str, module_name: str) -> str:
        return f"{file_path}::import::{module_name}"

    @staticmethod
    def _to_point_id(record_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, record_id))

    def _validate_record(self, record: FunctionVectorRecord) -> None:
        self._validate_dense_embedding(record.embedding)
        if self._hybrid:
            self._validate_sparse_embedding(record.sparse_indices, record.sparse_values)

    @staticmethod
    def _validate_dense_embedding(embedding: list[float]) -> None:
        if len(embedding) != VECTOR_SIZE:
            raise ValueError(
                f"Embedding must have {VECTOR_SIZE} dimensions, got {len(embedding)}"
            )

    @staticmethod
    def _validate_sparse_embedding(indices: list[int], values: list[float]) -> None:
        if not indices or not values:
            raise ValueError("Sparse embedding must not be empty")
        if len(indices) != len(values):
            raise ValueError("Sparse indices and values must have the same length")

    def _collection_is_compatible(self, info: Any) -> bool:
        params = info.config.params
        vectors = params.vectors
        sparse = params.sparse_vectors

        if self._hybrid:
            if not isinstance(vectors, dict) or DENSE_VECTOR_NAME not in vectors:
                return False
            if not sparse or SPARSE_VECTOR_NAME not in sparse:
                return False
            return True

        return not isinstance(vectors, dict)

    def _to_point(self, record: FunctionVectorRecord, point_id: str) -> PointStruct:
        payload: dict[str, Any] = {
            "id": record.id,
            "function_name": record.function_name,
            "summary": record.summary,
            "file_path": record.file_path,
            "record_type": record.record_type,
        }
        if record.docstring:
            payload["docstring"] = record.docstring
        if record.calls:
            payload["calls"] = record.calls
        if record.import_module:
            payload["import_module"] = record.import_module
        if record.file_hash is not None:
            payload["file_hash"] = record.file_hash
        if record.repo_path is not None:
            payload["repo_path"] = record.repo_path
        if record.line_start is not None:
            payload["line_start"] = record.line_start
        if record.line_end is not None:
            payload["line_end"] = record.line_end

        if self._hybrid:
            return PointStruct(
                id=point_id,
                vector={
                    DENSE_VECTOR_NAME: record.embedding,
                    SPARSE_VECTOR_NAME: SparseVector(
                        indices=record.sparse_indices,
                        values=record.sparse_values,
                    ),
                },
                payload=payload,
            )

        return PointStruct(id=point_id, vector=record.embedding, payload=payload)

    def _from_point(self, point: Any) -> FunctionVectorRecord:
        payload = point.payload or {}
        dense, sparse_indices, sparse_values = self._extract_vectors(point)
        return FunctionVectorRecord(
            id=payload["id"],
            function_name=payload["function_name"],
            summary=payload["summary"],
            file_path=payload["file_path"],
            embedding=dense,
            sparse_indices=sparse_indices,
            sparse_values=sparse_values,
            record_type=payload.get("record_type") or "function",
            file_hash=payload.get("file_hash"),
            repo_path=payload.get("repo_path"),
            line_start=payload.get("line_start"),
            line_end=payload.get("line_end"),
            import_module=payload.get("import_module"),
        )

    def _extract_vectors(
        self, point: Any
    ) -> tuple[list[float], list[int], list[float]]:
        sparse_indices: list[int] = []
        sparse_values: list[float] = []

        vector = point.vector
        if isinstance(vector, dict):
            dense_raw = vector.get(DENSE_VECTOR_NAME)
            if isinstance(dense_raw, list):
                dense = list(dense_raw)
            elif dense_raw is not None and len(vector) == 1:
                dense = list(next(iter(vector.values())))  # type: ignore[arg-type]
            else:
                dense = []

            sparse_vec = vector.get(SPARSE_VECTOR_NAME)
            if isinstance(sparse_vec, SparseVector):
                sparse_indices = list(sparse_vec.indices)
                sparse_values = list(sparse_vec.values)
        elif vector is not None:
            dense = list(vector)

        return dense, sparse_indices, sparse_values

    @staticmethod
    def _format_hits(
        points: list[Any],
        min_score: float | None,
    ) -> list[dict[str, Any]]:
        results = []
        for hit in points:
            if hit.payload is None:
                continue
            payload = hit.payload
            item: dict[str, Any] = {
                "id": payload["id"],
                "function_name": payload["function_name"],
                "summary": payload["summary"],
                "file_path": payload["file_path"],
                "record_type": payload.get("record_type") or "function",
                "score": hit.score,
            }
            if payload.get("docstring"):
                item["docstring"] = payload["docstring"]
            if payload.get("calls"):
                item["calls"] = payload["calls"]
            if payload.get("import_module"):
                item["import_module"] = payload["import_module"]
            if payload.get("line_start") is not None:
                item["line_start"] = payload["line_start"]
            if payload.get("line_end") is not None:
                item["line_end"] = payload["line_end"]
            results.append(item)
        if min_score is not None:
            results = [item for item in results if item["score"] >= min_score]
        return results
