from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str


class IngestRequest(BaseModel):
    repo_path: str = Field(description="Absolute or relative path to the repository root")
    force_reindex: bool = Field(
        default=False,
        description="Re-embed all files even when on-disk content hash is unchanged",
    )


class ScanResponse(BaseModel):
    repo_path: str
    file_count: int
    files: list[str]


class ParseRequest(BaseModel):
    repo_path: str | None = Field(
        default=None,
        description="Repository root to parse (all .py files)",
    )
    file_path: str | None = Field(
        default=None,
        description="Single Python file to parse",
    )


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, description="Natural language question about the repository")
    repo_path: str | None = Field(
        default=None,
        description="Repository root — required when expand_graph=true",
    )
    top_k: int = Field(default=5, ge=1, le=50)
    min_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Minimum relevance score for retrieved functions",
    )
    expand_graph: bool = Field(
        default=False,
        description="Include call-graph neighbors in context and ranking",
    )
    graph_depth: int = Field(default=1, ge=1, le=3)
    max_related: int = Field(default=20, ge=1, le=100)
    include_source: bool = Field(
        default=True,
        description="Include source snippets in the assembled context string",
    )
    prefer_llm: bool = Field(
        default=False,
        description="Force query-time LLM answering when a provider is configured",
    )


class SourceCitation(BaseModel):
    function_name: str
    file_path: str


class QueryResponse(BaseModel):
    question: str
    answer: str = Field(description="Plain-text answer from retrieval or an LLM provider")
    context: str = Field(description="Compressed context bundle sent to the LLM when routed")
    used_llm: bool = False
    route: str = Field(default="retrieval", description="retrieval or llm")
    llm_provider: str | None = Field(
        default=None,
        description="openrouter or cursor when route=llm",
    )
    intent: str | None = Field(
        default=None,
        description="Classified question intent: lookup, explain, reasoning, or generate",
    )
    confidence: float | None = Field(
        default=None,
        description="Top retrieval score when sources are present",
    )
    sources: list["FunctionSearchResult"]
    citations: list[SourceCitation] = Field(
        default_factory=list,
        description="Functions explicitly cited by the LLM answer",
    )
    related: list["GraphRelatedResult"] = Field(default_factory=list)
    graph_expanded: bool = False
    fallback_reason: str | None = Field(
        default=None,
        description="Why retrieval was used instead of an LLM provider, when applicable",
    )


class FunctionSearchResult(BaseModel):
    id: str
    function_name: str
    summary: str
    file_path: str
    score: float = Field(
        description=(
            "Relevance in [0, 1]: hybrid retrieval score, or min-max normalized "
            "rerank score when re-ranking ran"
        ),
    )
    line_start: int | None = Field(
        default=None,
        description="1-based start line of the function in file_path",
    )
    line_end: int | None = Field(
        default=None,
        description="1-based end line of the function in file_path",
    )
    retrieval_score: float | None = Field(
        default=None,
        description="Hybrid retrieval score before cross-encoder re-ranking",
    )
    rerank_score: float | None = Field(
        default=None,
        description="Raw cross-encoder logit when re-ranking ran (for debugging)",
    )
    graph_boost: float | None = Field(
        default=None,
        description="Score added from dependency-graph connectivity",
    )
    graph_source: str | None = Field(
        default=None,
        description="search = vector hit; graph = promoted from graph neighbor",
    )
    graph_seed_id: str | None = Field(
        default=None,
        description="Search hit id that pulled this result via the graph",
    )


class GraphRelatedResult(BaseModel):
    id: str
    function_name: str
    file_path: str
    summary: str = ""
    relation: str = Field(description="Graph link type: calls or called_by")
    distance: int = Field(ge=1, description="Hops from the seed search hit")
    seed_id: str = Field(description="Search hit id this neighbor is linked to")


class SearchResponse(BaseModel):
    query: str
    rerank_applied: bool = Field(
        default=False,
        description="True when cross-encoder re-ranking ran for this response",
    )
    graph_expanded: bool = Field(
        default=False,
        description="True when graph signals were used to re-rank or promote results",
    )
    results: list[FunctionSearchResult]
    related: list[GraphRelatedResult] = Field(
        default_factory=list,
        description="Graph neighbors not in final top_k (context only)",
    )


class IndexResponse(BaseModel):
    repo_path: str
    indexed_count: int
    skipped_count: int = 0
    deleted_count: int = 0
    indexed_files: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)
    functions: list[dict]


class IngestResponse(BaseModel):
    repo_path: str
    indexed_count: int
    skipped_count: int = 0
    deleted_count: int = 0
    indexed_files: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)
    functions: list[dict]
    node_count: int
    edge_count: int


class RepositoryMetadataResponse(BaseModel):
    repo_path: str
    status: str
    last_run_at: str | None = None
    last_run_type: str | None = None
    indexed_count: int = 0
    skipped_count: int = 0
    deleted_count: int = 0
    node_count: int | None = None
    edge_count: int | None = None
    error_message: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class RepositoryListResponse(BaseModel):
    repositories: list[RepositoryMetadataResponse]


class GraphBuildRequest(BaseModel):
    repo_path: str = Field(description="Repository root to build the dependency graph from")


class GraphNode(BaseModel):
    id: str
    name: str
    qualified_name: str
    class_name: str | None = None
    file_path: str
    calls: list[str] = Field(default_factory=list)


class GraphEdge(BaseModel):
    source: str
    target: str
    type: str
    call: str | None = None


class GraphResponse(BaseModel):
    repo_path: str
    node_count: int
    edge_count: int
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class DependenciesResponse(BaseModel):
    function: str
    qualified_name: str
    file_path: str
    class_name: str | None = None
    calls: list[str]
    called_by: list[str]
    imports: list[str]
