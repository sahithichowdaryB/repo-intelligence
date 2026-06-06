from unittest.mock import MagicMock, patch

from embeddings.sparse_generator import SparseEmbedding
from services import SearchService


def _cfg(*, rerank_enabled: bool = True):
    cfg = MagicMock()
    cfg.rerank_enabled = rerank_enabled
    cfg.rerank_candidate_multiplier = 4
    cfg.rerank_max_candidates = 50
    return cfg


@patch("services.search_service.load_settings", return_value=_cfg(rerank_enabled=True))
@patch("services.search_service.QdrantService")
@patch("services.search_service.SparseEmbeddingService")
@patch("services.search_service.EmbeddingService")
def test_search_applies_min_score_after_retrieval_when_reranking(
    mock_embedding_cls,
    mock_sparse_cls,
    mock_qdrant_cls,
    _mock_load,
):
    embedding = MagicMock()
    embedding.embed.return_value = [0.1] * 384
    mock_embedding_cls.return_value = embedding

    sparse = MagicMock()
    sparse.embed.return_value = SparseEmbedding(indices=[1], values=[0.5])
    mock_sparse_cls.return_value = sparse

    qdrant = MagicMock()
    qdrant.search.return_value = [
        {"function_name": "validate_jwt", "score": 0.9, "summary": "jwt"},
        {"function_name": "login", "score": 0.2, "summary": "login"},
    ]
    mock_qdrant_cls.return_value = qdrant

    rerank = MagicMock()
    rerank.rerank.return_value = [
        {"function_name": "validate_jwt", "score": 5.0, "retrieval_score": 0.9},
    ]

    SearchService(rerank_service=rerank).search("jwt", top_k=5, min_score=0.3)

    assert qdrant.search.call_args.kwargs["min_score"] is None
    rerank_input = rerank.rerank.call_args.args[1]
    assert len(rerank_input) == 1
    assert rerank_input[0]["function_name"] == "validate_jwt"
