class ContextBuilder:
    """Assemble compressed, relevance-ranked context for LLM invocation."""

    def build(self, query: str, chunks: list[dict]) -> str:
        raise NotImplementedError("Context building will be implemented in Phase 4")
