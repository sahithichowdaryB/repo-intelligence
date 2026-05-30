from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from embeddings import EmbeddingGenerator
from services import EmbeddingService


@patch("embeddings.generator.SentenceTransformer")
def test_embed_function_summary_returns_vector(mock_transformer_cls: MagicMock):
    mock_model = MagicMock()
    mock_transformer_cls.return_value = mock_model
    mock_model.encode.return_value = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    generator = EmbeddingGenerator()
    vector = generator.embed_function_summary(
        "validate_jwt: Validate JWT token and return user data"
    )

    mock_transformer_cls.assert_called_once_with("all-MiniLM-L6-v2")
    mock_model.encode.assert_called_once_with(
        "validate_jwt: Validate JWT token and return user data",
        convert_to_numpy=True,
    )
    assert vector == pytest.approx([0.1, 0.2, 0.3])


@patch("embeddings.generator.SentenceTransformer")
def test_embed_batch(mock_transformer_cls: MagicMock):
    mock_model = MagicMock()
    mock_transformer_cls.return_value = mock_model
    mock_model.encode.return_value = np.array(
        [[0.1, 0.2], [0.3, 0.4]],
        dtype=np.float32,
    )

    vectors = EmbeddingGenerator().embed_function_summaries(
        ["summary one", "summary two"]
    )

    assert np.allclose(vectors, [[0.1, 0.2], [0.3, 0.4]])


def test_embedding_service_rejects_empty_summary():
    service = EmbeddingService(generator=MagicMock())
    with pytest.raises(ValueError, match="must not be empty"):
        service.embed("   ")


@patch("embeddings.generator.SentenceTransformer")
def test_embedding_service_delegates_to_generator(mock_transformer_cls: MagicMock):
    mock_model = MagicMock()
    mock_transformer_cls.return_value = mock_model
    mock_model.encode.return_value = np.zeros(384, dtype=np.float32)

    vector = EmbeddingService().embed("login: Authenticate user login")

    assert len(vector) == 384
