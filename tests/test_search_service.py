from unittest.mock import MagicMock, patch

import pytest

from embeddings.sparse_generator import SparseEmbedding
from services import SearchService


def _cfg(*, rerank_enabled: bool = True):
    cfg = MagicMock()
    cfg.rerank_enabled = rerank_enabled
    cfg.rerank_candidate_multiplier = 4
    cfg.rerank_max_candidates = 50
    return cfg


@patch("services.search_service.load_settings", return_value=_cfg(rerank_enabled=True))
def test_search_embeds_query_and_queries_qdrant_hybrid(_mock_load):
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

    rerank = MagicMock()
    rerank.rerank.return_value = [
        {
            "id": "auth.py::validate_jwt",
            "function_name": "validate_jwt",
            "summary": "validate_jwt: Validate JWT",
            "file_path": "/repo/auth.py",
            "score": 8.5,
            "retrieval_score": 0.9,
        }
    ]

    results = SearchService(
        embedding_service=embedding,
        sparse_embedding_service=sparse,
        qdrant_service=qdrant,
        rerank_service=rerank,
    ).search("  Where   is JWT validated?  ", top_k=5)

    expected_query = "Where is JWT validated? validate_jwt jwt token"
    embedding.embed.assert_called_once_with(expected_query)
    sparse.embed.assert_called_once_with(expected_query)
    qdrant.search.assert_called_once()
    qdrant_kwargs = qdrant.search.call_args.kwargs
    assert qdrant_kwargs["limit"] >= 5
    assert qdrant_kwargs["min_score"] is None

    rerank.rerank.assert_called_once()
    assert rerank.rerank.call_args.kwargs["top_k"] == 5
    assert results[0]["function_name"] == "validate_jwt"
    assert results[0]["retrieval_score"] == 0.9


@patch("services.search_service.load_settings", return_value=_cfg(rerank_enabled=False))
def test_search_without_rerank_omits_retrieval_score(_mock_load):
    qdrant = MagicMock()
    qdrant.search.return_value = [
        {
            "id": "auth.py::validate_jwt",
            "function_name": "validate_jwt",
            "summary": "jwt",
            "file_path": "/repo/auth.py",
            "score": 0.9,
            "retrieval_score": 0.9,
        }
    ]

    results = SearchService(
        embedding_service=MagicMock(embed=MagicMock(return_value=[0.1] * 384)),
        sparse_embedding_service=MagicMock(
            embed=MagicMock(
                return_value=SparseEmbedding(indices=[1], values=[0.5])
            )
        ),
        qdrant_service=qdrant,
    ).search("jwt", top_k=5)

    assert "retrieval_score" not in results[0]
    assert results[0]["score"] == 0.9


@patch("services.search_service.load_settings", return_value=_cfg(rerank_enabled=False))
def test_search_without_rerank_uses_top_k_only(_mock_load):
    qdrant = MagicMock()
    qdrant.search.return_value = [{"id": "a", "score": 0.5}]

    SearchService(
        embedding_service=MagicMock(embed=MagicMock(return_value=[0.1] * 384)),
        sparse_embedding_service=MagicMock(
            embed=MagicMock(
                return_value=SparseEmbedding(indices=[1], values=[0.5])
            )
        ),
        qdrant_service=qdrant,
        rerank_service=MagicMock(),
    ).search("jwt", top_k=3)

    assert qdrant.search.call_args.kwargs["limit"] == 3
