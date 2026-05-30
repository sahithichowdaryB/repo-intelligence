from unittest.mock import MagicMock

import pytest

from embeddings import EmbeddingGenerator
from models.entities import FunctionVectorRecord
from services import QdrantService


def _sample_record(record_id: str = "auth.py::validate_jwt") -> FunctionVectorRecord:
    return FunctionVectorRecord(
        id=record_id,
        function_name="validate_jwt",
        summary="validate_jwt: Validate JWT token and return user data",
        embedding=[0.0] * EmbeddingGenerator.EMBEDDING_DIMENSION,
        file_path="/repo/sample_repo/auth.py",
    )


def test_store_creates_collection_and_upserts_point():
    client = MagicMock()
    client.collection_exists.return_value = False

    service = QdrantService(client=client)
    point_id = service.store(_sample_record())

    client.create_collection.assert_called_once()
    client.upsert.assert_called_once()
    points = client.upsert.call_args.kwargs["points"]
    assert len(points) == 1
    assert points[0].payload["function_name"] == "validate_jwt"
    assert points[0].payload["summary"].startswith("validate_jwt:")
    assert points[0].payload["file_path"].endswith("auth.py")
    assert len(points[0].vector) == 384
    assert point_id == service._to_point_id("auth.py::validate_jwt")


def test_store_batch():
    client = MagicMock()
    client.collection_exists.return_value = True

    service = QdrantService(client=client)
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
            vector=record.embedding,
        )
    ]

    result = QdrantService(client=client).get(record.id)

    client.retrieve.assert_called_once_with(
        collection_name="functions",
        ids=[point_id],
        with_vectors=True,
    )
    assert result is not None
    assert result.function_name == "validate_jwt"


def test_search_returns_payload_and_score():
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
                },
            )
        ]
    )

    results = QdrantService(client=client).search([0.1] * 384, limit=5, min_score=0.5)

    client.query_points.assert_called_once()
    assert client.query_points.call_args.kwargs["score_threshold"] == 0.5

    assert len(results) == 1
    assert results[0]["function_name"] == "validate_jwt"
    assert results[0]["score"] == 0.91


def test_store_rejects_wrong_embedding_size():
    record = _sample_record()
    record.embedding = [0.0, 1.0]
    with pytest.raises(ValueError, match="384 dimensions"):
        QdrantService(client=MagicMock()).store(record)


def test_build_record_id():
    assert QdrantService.build_record_id("/repo/auth.py", "login") == "/repo/auth.py::login"
