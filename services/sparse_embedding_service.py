from embeddings.sparse_generator import SparseEmbedding, SparseEmbeddingGenerator
from backend.core.config import settings


def build_sparse_index_text(function_name: str, summary: str) -> str:
    """Text indexed for BM25 — function names + summary for exact-term matching."""
    return f"{function_name} {summary}".strip()


class SparseEmbeddingService:
    def __init__(self, generator: SparseEmbeddingGenerator | None = None) -> None:
        self._generator = generator or SparseEmbeddingGenerator(
            model_name=settings.sparse_embedding_model
        )

    def embed(self, text: str) -> SparseEmbedding:
        return self._generator.embed(text)

    def embed_batch(self, texts: list[str]) -> list[SparseEmbedding]:
        return self._generator.embed_batch(texts)
