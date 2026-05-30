import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from backend.core.config import settings
from embeddings import EmbeddingGenerator
from models.entities import FunctionVectorRecord

COLLECTION_NAME = "functions"
VECTOR_SIZE = EmbeddingGenerator.EMBEDDING_DIMENSION


class QdrantService:
    """Store and search function embeddings in Qdrant."""

    def __init__(
        self,
        url: str | None = None,
        collection_name: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self._url = url or settings.qdrant_url
        self._collection = collection_name or settings.qdrant_collection_name
        self._client = client or QdrantClient(
            url=self._url,
            check_compatibility=False,
            timeout=settings.qdrant_timeout,
        )

    def ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection):
            return
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    def store(self, record: FunctionVectorRecord) -> str:
        self._validate_embedding(record.embedding)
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
            self._validate_embedding(record.embedding)

        self.ensure_collection()
        points = [self._to_point(record, self._to_point_id(record.id)) for record in records]
        self._client.upsert(collection_name=self._collection, points=points)
        return len(points)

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
        embedding: list[float],
        *,
        limit: int = 10,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        self._validate_embedding(embedding)
        if not self._client.collection_exists(self._collection):
            return []

        response = self._client.query_points(
            collection_name=self._collection,
            query=embedding,
            limit=limit,
            with_payload=True,
            score_threshold=min_score,
        )

        results = [
            {
                "id": hit.payload["id"],
                "function_name": hit.payload["function_name"],
                "summary": hit.payload["summary"],
                "file_path": hit.payload["file_path"],
                "score": hit.score,
            }
            for hit in response.points
            if hit.payload is not None
        ]
        if min_score is not None:
            results = [item for item in results if item["score"] >= min_score]
        return results

    @staticmethod
    def build_record_id(file_path: str, function_name: str) -> str:
        return f"{file_path}::{function_name}"

    @staticmethod
    def _to_point_id(record_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, record_id))

    @staticmethod
    def _validate_embedding(embedding: list[float]) -> None:
        if len(embedding) != VECTOR_SIZE:
            raise ValueError(
                f"Embedding must have {VECTOR_SIZE} dimensions, got {len(embedding)}"
            )

    def _to_point(self, record: FunctionVectorRecord, point_id: str) -> PointStruct:
        return PointStruct(
            id=point_id,
            vector=record.embedding,
            payload={
                "id": record.id,
                "function_name": record.function_name,
                "summary": record.summary,
                "file_path": record.file_path,
            },
        )

    @staticmethod
    def _from_point(point: Any) -> FunctionVectorRecord:
        payload = point.payload or {}
        return FunctionVectorRecord(
            id=payload["id"],
            function_name=payload["function_name"],
            summary=payload["summary"],
            file_path=payload["file_path"],
            embedding=list(point.vector),
        )
