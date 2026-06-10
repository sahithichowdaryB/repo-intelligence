from unittest.mock import MagicMock

import pytest
from qdrant_client.models import Fusion, FusionQuery, SparseVector

from embeddings import EmbeddingGenerator
from models.entities import FunctionVectorRecord
from services import QdrantService
from services.qdrant_service import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME


def _sample_record(record_id: str = "auth.py::validate_jwt") -> FunctionVectorRecord:
    return FunctionVectorRecord(
        id=record_id,
        function_name="validate_jwt",
        summary="validate_jwt: Validate JWT token and return user data",
        embedding=[0.0] * EmbeddingGenerator.EMBEDDING_DIMENSION,
        sparse_indices=[10, 20],
        sparse_values=[0.6, 0.4],
        file_path="/repo/sample_repo/auth.py",
    )


def test_store_creates_hybrid_collection_and_upserts_point():
    client = MagicMock()
    client.collection_exists.return_value = False

    record = _sample_record()
    record.line_start = 10
    record.line_end = 25
    service = QdrantService(client=client, hybrid_search=True)
    point_id = service.store(record)

    client.create_collection.assert_called_once()
    kwargs = client.create_collection.call_args.kwargs
    assert DENSE_VECTOR_NAME in kwargs["vectors_config"]
    assert SPARSE_VECTOR_NAME in kwargs["sparse_vectors_config"]

    client.upsert.assert_called_once()
    points = client.upsert.call_args.kwargs["points"]
    assert len(points) == 1
    assert points[0].payload["function_name"] == "validate_jwt"
    assert points[0].payload["line_start"] == 10
    assert points[0].payload["line_end"] == 25
    assert DENSE_VECTOR_NAME in points[0].vector
    assert len(points[0].vector[DENSE_VECTOR_NAME]) == 384
    assert SPARSE_VECTOR_NAME in points[0].vector
    assert point_id == service._to_point_id("auth.py::validate_jwt")


def test_store_batch():
    client = MagicMock()
    client.collection_exists.return_value = True
    client.get_collection.return_value = MagicMock(
        config=MagicMock(
            params=MagicMock(
                vectors={DENSE_VECTOR_NAME: MagicMock()},
                sparse_vectors={SPARSE_VECTOR_NAME: MagicMock()},
            )
        )
    )

    service = QdrantService(client=client, hybrid_search=True)
    records = [
        _sample_record("auth.py::validate_jwt"),
        _sample_record("auth.py::login"),
    ]
    count = service.store_batch(records)

    assert count == 2
    client.upsert.assert_called_once()
    assert len(client.upsert.call_args.kwargs["points"]) == 2


def test_get_returns_record():
    client = MagicMock()
    client.collection_exists.return_value = True
    record = _sample_record()
    point_id = QdrantService._to_point_id(record.id)
    client.retrieve.return_value = [
        MagicMock(
            payload={
                "id": record.id,
                "function_name": record.function_name,
                "summary": record.summary,
                "file_path": record.file_path,
            },
            vector={
                DENSE_VECTOR_NAME: record.embedding,
                SPARSE_VECTOR_NAME: SparseVector(
                    indices=record.sparse_indices,
                    values=record.sparse_values,
                ),
            },
        )
    ]

    result = QdrantService(client=client, hybrid_search=True).get(record.id)

    assert result is not None
    assert result.function_name == "validate_jwt"
    assert result.sparse_indices == [10, 20]


def test_hybrid_search_uses_rrf_fusion():
    client = MagicMock()
    client.collection_exists.return_value = True
    client.query_points.return_value = MagicMock(
        points=[
            MagicMock(
                score=0.91,
                payload={
                    "id": "auth.py::validate_jwt",
                    "function_name": "validate_jwt",
                    "summary": "validate_jwt: Validate JWT",
                    "file_path": "/repo/auth.py",
                    "line_start": 5,
                    "line_end": 20,
                },
            )
        ]
    )

    results = QdrantService(client=client, hybrid_search=True).search(
        [0.1] * 384,
        [1, 2],
        [0.5, 0.3],
        limit=5,
        min_score=0.5,
    )

    client.query_points.assert_called_once()
    kwargs = client.query_points.call_args.kwargs
    assert isinstance(kwargs["query"], FusionQuery)
    assert kwargs["query"].fusion == Fusion.RRF
    assert len(kwargs["prefetch"]) == 2
    assert kwargs["score_threshold"] == 0.5
    assert len(results) == 1
    assert results[0]["function_name"] == "validate_jwt"
    assert results[0]["line_start"] == 5
    assert results[0]["line_end"] == 20


def test_store_rejects_wrong_embedding_size():
    record = _sample_record()
    record.embedding = [0.0, 1.0]
    with pytest.raises(ValueError, match="384 dimensions"):
        QdrantService(client=MagicMock(), hybrid_search=True).store(record)


def test_store_rejects_empty_sparse():
    record = _sample_record()
    record.sparse_indices = []
    record.sparse_values = []
    with pytest.raises(ValueError, match="Sparse embedding"):
        QdrantService(client=MagicMock(), hybrid_search=True).store(record)


def test_build_record_id():
    assert QdrantService.build_record_id("/repo/auth.py", "login") == "/repo/auth.py::login"
