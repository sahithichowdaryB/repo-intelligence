from embeddings.sparse_generator import SparseEmbedding, SparseEmbeddingGenerator
from backend.core.config import settings
from services.search_text import build_sparse_index_text

__all__ = ["SparseEmbeddingService", "build_sparse_index_text"]


class SparseEmbeddingService:
    def __init__(self, generator: SparseEmbeddingGenerator | None = None) -> None:
        self._generator = generator or SparseEmbeddingGenerator(
            model_name=settings.sparse_embedding_model
        )

    def embed(self, text: str) -> SparseEmbedding:
        return self._generator.embed(text)

    def embed_batch(self, texts: list[str]) -> list[SparseEmbedding]:
        return self._generator.embed_batch(texts)
