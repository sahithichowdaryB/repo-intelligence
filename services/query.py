from services.ask_service import AskService


class QueryService:
    """Answer developer questions via retrieval or Cursor."""

    def __init__(self, ask_service: AskService | None = None) -> None:
        self._ask = ask_service or AskService()

    def ask(
        self,
        question: str,
        *,
        repo_path: str | None = None,
        top_k: int = 5,
        min_score: float | None = None,
        expand_graph: bool = False,
        graph_depth: int = 1,
        max_related: int = 20,
        include_source: bool = True,
        prefer_llm: bool = False,
    ) -> dict:
        return self._ask.ask(
            question,
            repo_path=repo_path,
            top_k=top_k,
            min_score=min_score,
            expand_graph=expand_graph,
            graph_depth=graph_depth,
            max_related=max_related,
            include_source=include_source,
            prefer_llm=prefer_llm,
        )
