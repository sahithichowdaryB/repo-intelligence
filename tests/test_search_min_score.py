from unittest.mock import MagicMock, patch

from services import SearchService


@patch("services.search_service.QdrantService")
@patch("services.search_service.SparseEmbeddingService")
@patch("services.search_service.EmbeddingService")
def test_search_applies_min_score(
    mock_embedding_cls,
    mock_sparse_cls,
    mock_qdrant_cls,
):
    embedding = MagicMock()
    embedding.embed.return_value = [0.1] * 384
    mock_embedding_cls.return_value = embedding

    sparse = MagicMock()
    sparse.embed.return_value = MagicMock(indices=[1], values=[0.5])
    mock_sparse_cls.return_value = sparse

    qdrant = MagicMock()
    qdrant.search.return_value = [
        {"function_name": "validate_jwt", "score": 0.9},
        {"function_name": "login", "score": 0.2},
    ]
    mock_qdrant_cls.return_value = qdrant

    SearchService().search("jwt", top_k=5, min_score=0.3)

    qdrant.search.assert_called_once_with(
        [0.1] * 384,
        [1],
        [0.5],
        limit=5,
        min_score=0.3,
    )
