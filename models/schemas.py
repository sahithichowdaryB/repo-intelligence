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
    question: str
    top_k: int = Field(default=10, ge=1, le=50)


class QueryResponse(BaseModel):
    question: str
    results: list[dict]
    used_llm: bool = False


class FunctionSearchResult(BaseModel):
    id: str
    function_name: str
    summary: str
    file_path: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[FunctionSearchResult]


class IndexResponse(BaseModel):
    repo_path: str
    indexed_count: int
    skipped_count: int = 0
    deleted_count: int = 0
    indexed_files: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)
    functions: list[dict]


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
