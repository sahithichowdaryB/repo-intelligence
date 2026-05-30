from services.embedding_service import EmbeddingService
from services.qdrant_service import QdrantService


class SearchService:
    """Embed a natural-language query and retrieve matching functions from Qdrant."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        qdrant_service: QdrantService | None = None,
    ) -> None:
        self._embedding = embedding_service or EmbeddingService()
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

        embedding = self._embedding.embed(text)
        return self._qdrant.search(embedding, limit=top_k, min_score=min_score)
