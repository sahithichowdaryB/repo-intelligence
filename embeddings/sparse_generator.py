from dataclasses import dataclass

from fastembed import SparseTextEmbedding


@dataclass(frozen=True)
class SparseEmbedding:
    indices: list[int]
    values: list[float]


class SparseEmbeddingGenerator:
    """BM25-style sparse vectors for keyword-aware hybrid search (Qdrant/bm25)."""

    DEFAULT_MODEL = "Qdrant/bm25"

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or self.DEFAULT_MODEL
        self._model: SparseTextEmbedding | None = None

    @property
    def model(self) -> SparseTextEmbedding:
        if self._model is None:
            self._model = SparseTextEmbedding(model_name=self._model_name)
        return self._model

    def embed(self, text: str) -> SparseEmbedding:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty")
        return self.embed_batch([cleaned])[0]

    def embed_batch(self, texts: list[str]) -> list[SparseEmbedding]:
        cleaned = [text.strip() for text in texts]
        if any(not text for text in cleaned):
            raise ValueError("Texts must not be empty")
        if not cleaned:
            return []

        embeddings = list(self.model.embed(cleaned))
        return [
            SparseEmbedding(
                indices=embedding.indices.tolist(),
                values=embedding.values.tolist(),
            )
            for embedding in embeddings
        ]
