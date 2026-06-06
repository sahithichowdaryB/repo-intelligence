from typing import Any

from backend.core.config import Settings, load_settings
from services.embedding_service import EmbeddingService
from services.qdrant_service import QdrantService
from services.rerank_service import NoOpRerankService, Reranker, create_rerank_service
from services.search_text import enrich_search_query
from services.sparse_embedding_service import SparseEmbeddingService


class SearchService:
    """Hybrid retrieval (dense + sparse) with optional cross-encoder re-ranking."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        sparse_embedding_service: SparseEmbeddingService | None = None,
        qdrant_service: QdrantService | None = None,
        rerank_service: Reranker | None = None,
    ) -> None:
        self._embedding = embedding_service or EmbeddingService()
        self._sparse = sparse_embedding_service or SparseEmbeddingService()
        self._qdrant = qdrant_service or QdrantService()
        self._rerank_override = rerank_service

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        text = enrich_search_query(query)
        if not text:
            raise ValueError("Query must not be empty")

        cfg = load_settings()
        candidate_limit = self._candidate_limit(top_k, cfg)
        dense_embedding = self._embedding.embed(text)
        sparse = self._sparse.embed(text)

        # Broader pool for re-ranking; min_score applied after fusion/rerank.
        retrieval_min_score = None if cfg.rerank_enabled else min_score
        candidates = self._qdrant.search(
            dense_embedding,
            sparse.indices,
            sparse.values,
            limit=candidate_limit,
            min_score=retrieval_min_score,
        )

        if min_score is not None and cfg.rerank_enabled:
            candidates = [
                item for item in candidates if item.get("score", 0) >= min_score
            ]

        reranker = self._get_reranker(cfg)
        results = reranker.rerank(text, candidates, top_k=top_k)
        if not cfg.rerank_enabled:
            return [self._strip_retrieval_score(item) for item in results]
        return results

    def _get_reranker(self, cfg: Settings | None = None) -> Reranker:
        if self._rerank_override is not None:
            return self._rerank_override
        return create_rerank_service(cfg)

    @staticmethod
    def _strip_retrieval_score(result: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in result.items() if key != "retrieval_score"}

    @staticmethod
    def _candidate_limit(top_k: int, cfg: Settings) -> int:
        if not cfg.rerank_enabled:
            return top_k
        expanded = top_k * cfg.rerank_candidate_multiplier
        return min(max(expanded, top_k), cfg.rerank_max_candidates)
