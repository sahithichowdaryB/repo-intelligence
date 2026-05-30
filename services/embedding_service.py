from embeddings import EmbeddingGenerator
from config.settings import settings

class EmbeddingService:
    """Turn a function summary string into an embedding vector."""

    def __init__(self, generator: EmbeddingGenerator | None = None) -> None:
        self._generator = (
            generator
            or EmbeddingGenerator(
                model_name=settings.EMBEDDING_MODEL
            )
        )

    def embed(self, function_summary: str) -> list[float]:
        summary = function_summary.strip()
        if not summary:
            raise ValueError("Function summary must not be empty")
        return self._generator.embed_function_summary(summary)

    def embed_batch(self, function_summaries: list[str]) -> list[list[float]]:
        cleaned = [summary.strip() for summary in function_summaries]
        if any(not summary for summary in cleaned):
            raise ValueError("Function summaries must not be empty")
        return self._generator.embed_function_summaries(cleaned)
