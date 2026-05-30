class SemanticSearchEngine:
    """Query vector store and rank relevant code context."""

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        raise NotImplementedError("Semantic search will be implemented in Phase 2")
