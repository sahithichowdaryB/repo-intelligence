from unittest.mock import MagicMock

from services import SearchService


def test_search_embeds_query_and_queries_qdrant():
    embedding = MagicMock()
    embedding.embed.return_value = [0.1] * 384

    qdrant = MagicMock()
    qdrant.search.return_value = [
        {
            "id": "auth.py::validate_jwt",
            "function_name": "validate_jwt",
            "summary": "validate_jwt: Validate JWT",
            "file_path": "/repo/auth.py",
            "score": 0.88,
        }
    ]

    results = SearchService(
        embedding_service=embedding,
        qdrant_service=qdrant,
    ).search("Where is JWT validated?", top_k=5)

    embedding.embed.assert_called_once_with("Where is JWT validated?")
    qdrant.search.assert_called_once()
    qdrant.search.assert_called_with([0.1] * 384, limit=5, min_score=None)
    assert results[0]["function_name"] == "validate_jwt"
