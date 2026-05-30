from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """Generate vector embeddings for function summaries using sentence-transformers."""

    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION = 384

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or self.DEFAULT_MODEL
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed_function_summary(self, summary: str) -> list[float]:
        vector = self.model.encode(summary, convert_to_numpy=True)
        return vector.tolist()

    def embed_function_summaries(self, summaries: list[str]) -> list[list[float]]:
        if not summaries:
            return []
        vectors = self.model.encode(summaries, convert_to_numpy=True)
        return [vector.tolist() for vector in vectors]
