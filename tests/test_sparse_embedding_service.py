from unittest.mock import MagicMock, patch

from embeddings.sparse_generator import SparseEmbedding
from services.sparse_embedding_service import (
    SparseEmbeddingService,
    build_sparse_index_text,
)


def test_sparse_generator_embed_returns_first_batch_item():
    from embeddings.sparse_generator import SparseEmbeddingGenerator

    generator = SparseEmbeddingGenerator()
    generator.embed_batch = lambda texts: [  # type: ignore[method-assign]
        __import__(
            "embeddings.sparse_generator", fromlist=["SparseEmbedding"]
        ).SparseEmbedding(indices=[1], values=[0.5])
    ]
    result = generator.embed("validate_jwt")
    assert result.indices == [1]


def test_build_sparse_index_text():
    text = build_sparse_index_text(
        "auth.validate_jwt",
        "Validates JWT tokens",
        file_path="/repo/auth.py",
    )
    assert "auth.validate_jwt" in text
    assert "validate jwt" in text
    assert "auth.py" in text
    assert "Validates JWT" in text


@patch("services.sparse_embedding_service.SparseEmbeddingGenerator")
def test_sparse_embedding_service_embed(mock_generator_cls: MagicMock):
    mock_generator_cls.return_value.embed.return_value = SparseEmbedding(
        indices=[1, 42],
        values=[0.5, 0.3],
    )

    result = SparseEmbeddingService().embed("validate_jwt")

    assert result.indices == [1, 42]
    assert result.values == [0.5, 0.3]
