from unittest.mock import MagicMock

from embeddings.sparse_generator import SparseEmbedding
from services import SearchService


def test_search_embeds_query_and_queries_qdrant_hybrid():
    embedding = MagicMock()
    embedding.embed.return_value = [0.1] * 384

    sparse = MagicMock()
    sparse.embed.return_value = SparseEmbedding(indices=[1, 2], values=[0.5, 0.3])

    qdrant = MagicMock()
    qdrant.search.return_value = [
        {
            "id": "auth.py::validate_jwt",
            "function_name": "validate_jwt",
            "summary": "validate_jwt: Validate JWT",
            "file_path": "/repo/auth.py",
            "score": 0.9,
        }
    ]

    results = SearchService(
        embedding_service=embedding,
        sparse_embedding_service=sparse,
        qdrant_service=qdrant,
    ).search("Where is JWT validated?", top_k=5)

    embedding.embed.assert_called_once_with("Where is JWT validated?")
    sparse.embed.assert_called_once_with("Where is JWT validated?")
    qdrant.search.assert_called_once_with(
        [0.1] * 384,
        [1, 2],
        [0.5, 0.3],
        limit=5,
        min_score=None,
    )
    assert results[0]["function_name"] == "validate_jwt"
