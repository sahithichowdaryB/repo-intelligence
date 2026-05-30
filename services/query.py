from services.search_service import SearchService


class QueryService:
    """Answer developer questions via semantic search without an LLM."""

    def __init__(self, search_service: SearchService | None = None) -> None:
        self._search = search_service or SearchService()

    def ask(
        self,
        question: str,
        top_k: int = 10,
        min_score: float | None = None,
    ) -> list[dict]:
        return self._search.search(question, top_k=top_k, min_score=min_score)
