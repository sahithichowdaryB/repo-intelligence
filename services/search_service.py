from services.embedding_service import EmbeddingService
from services.qdrant_service import QdrantService
from services.sparse_embedding_service import SparseEmbeddingService


class SearchService:
    """Hybrid search: dense semantic + sparse BM25, fused with RRF in Qdrant."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        sparse_embedding_service: SparseEmbeddingService | None = None,
        qdrant_service: QdrantService | None = None,
    ) -> None:
        self._embedding = embedding_service or EmbeddingService()
        self._sparse = sparse_embedding_service or SparseEmbeddingService()
        self._qdrant = qdrant_service or QdrantService()

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        min_score: float | None = None,
    ) -> list[dict]:
        text = query.strip()
        if not text:
            raise ValueError("Query must not be empty")

        dense_embedding = self._embedding.embed(text)
        sparse = self._sparse.embed(text)
        return self._qdrant.search(
            dense_embedding,
            sparse.indices,
            sparse.values,
            limit=top_k,
            min_score=min_score,
        )
