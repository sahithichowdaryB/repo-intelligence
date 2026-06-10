from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from models.schemas import (
    DependenciesResponse,
    GraphBuildRequest,
    GraphResponse,
    IngestRequest,
    IngestResponse,
    IndexResponse,
    ParseRequest,
    QueryRequest,
    QueryResponse,
    RepositoryListResponse,
    RepositoryMetadataResponse,
    ScanResponse,
    SearchResponse,
)
from backend.core.config import load_settings
from services import (
    AskService,
    DependencyGraphService,
    IndexService,
    IngestionService,
    PythonParserService,
    RepositoryScannerService,
    SearchService,
)
from services.graph_expansion_service import GraphExpansionService
from services.repo_metadata_service import create_repo_metadata_service
from services.rerank_service import CrossEncoderRerankService, create_rerank_service

router = APIRouter(prefix="/api/v1", tags=["api"])

_scanner = RepositoryScannerService()
_parser = PythonParserService()
_search: SearchService | None = None
_search_graph: GraphExpansionService | None = None
_ask: AskService | None = None
_index: IndexService | None = None
_graph: DependencyGraphService | None = None
_ingest: IngestionService | None = None
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _get_search() -> SearchService:
    global _search
    if _search is None:
        _search = SearchService()
    return _search


def _get_search_graph() -> GraphExpansionService:
    global _search_graph
    if _search_graph is None:
        _search_graph = GraphExpansionService()
    return _search_graph


def _get_ask() -> AskService:
    global _ask
    if _ask is None:
        _ask = AskService(search_graph=_get_search_graph())
    return _ask


def _get_index() -> IndexService:
    global _index
    if _index is None:
        _index = IndexService()
    return _index


def _get_graph() -> DependencyGraphService:
    global _graph
    if _graph is None:
        _graph = DependencyGraphService()
    return _graph


def _get_ingest() -> IngestionService:
    global _ingest
    if _ingest is None:
        _ingest = IngestionService(
            index_service=_get_index(),
            graph_service=_get_graph(),
        )
    return _ingest


def _resolve_path(path: str) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = (_PROJECT_ROOT / resolved).resolve()
    return resolved


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@router.get("/repos", response_model=RepositoryListResponse)
def list_indexed_repositories() -> RepositoryListResponse:
    rows = create_repo_metadata_service().list_repositories()
    return RepositoryListResponse(
        repositories=[RepositoryMetadataResponse(**row) for row in rows]
    )


@router.get("/repos/status", response_model=RepositoryMetadataResponse)
def get_repository_status(
    repo_path: str = Query(..., description="Repository root"),
) -> RepositoryMetadataResponse:
    resolved = str(_resolve_path(repo_path))
    row = create_repo_metadata_service().get_repository(resolved)
    if row is None:
        raise HTTPException(status_code=404, detail="Repository not indexed")
    return RepositoryMetadataResponse(**row)


@router.post("/scan", response_model=ScanResponse)
def scan_repository(request: IngestRequest) -> ScanResponse:
    repo_path = _resolve_path(request.repo_path)

    try:
        files = _scanner.list_files(repo_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return ScanResponse(
        repo_path=str(repo_path),
        file_count=len(files),
        files=[str(path) for path in files],
    )


@router.post("/parse")
def parse_python(request: ParseRequest) -> dict:
    if request.file_path and request.repo_path:
        raise HTTPException(
            status_code=400,
            detail="Provide either repo_path or file_path, not both",
        )
    if not request.file_path and not request.repo_path:
        raise HTTPException(
            status_code=400,
            detail="Provide repo_path or file_path",
        )

    try:
        if request.file_path:
            return _parser.parse_file(_resolve_path(request.file_path))
        return _parser.parse_repository(_resolve_path(request.repo_path or ""))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/ingest", response_model=IngestResponse)
def ingest_repository(request: IngestRequest) -> IngestResponse:
    repo_path = _resolve_path(request.repo_path)

    try:
        result = _get_ingest().ingest(
            repo_path,
            force_reindex=request.force_reindex,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ingestion unavailable: {exc}",
        ) from exc

    return IngestResponse(**result)


@router.post("/index", response_model=IndexResponse)
def index_repository(request: IngestRequest) -> IndexResponse:
    repo_path = _resolve_path(request.repo_path)

    try:
        result = _get_index().index_repository(
            repo_path,
            force_reindex=request.force_reindex,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Indexing unavailable: {exc}",
        ) from exc

    return IndexResponse(**result)


@router.post("/graph/build", response_model=GraphResponse)
def build_dependency_graph(request: GraphBuildRequest) -> GraphResponse:
    repo_path = _resolve_path(request.repo_path)
    try:
        graph = _get_graph().build(repo_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return GraphResponse(**graph)


@router.get("/graph", response_model=GraphResponse)
def get_dependency_graph(
    repo_path: str = Query(..., description="Repository root"),
) -> GraphResponse:
    try:
        graph = _get_graph().get_graph(_resolve_path(repo_path))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return GraphResponse(**graph)


@router.get("/dependencies", response_model=DependenciesResponse)
def get_function_dependencies(
    repo_path: str = Query(..., description="Repository root"),
    function: str = Query(..., min_length=1, description="Function or qualified name"),
    file_path: str | None = Query(default=None, description="Optional file path filter"),
) -> DependenciesResponse:
    try:
        resolved_file = _resolve_path(file_path) if file_path else None
        result = _get_graph().get_dependencies(
            _resolve_path(repo_path),
            function,
            file_path=str(resolved_file) if resolved_file else None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return DependenciesResponse(**result)


@router.get("/search", response_model=SearchResponse)
def search_functions(
    q: str = Query(..., min_length=1, description="Natural language search query"),
    top_k: int = Query(default=10, ge=1, le=50),
    min_score: float | None = Query(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity score (e.g. 0.3)",
    ),
    repo_path: str | None = Query(
        default=None,
        description="Repository root — required when expand_graph=true",
    ),
    expand_graph: bool = Query(
        default=False,
        description=(
            "Use dependency graph to boost connected hits, promote callees/callers, "
            "and demote disconnected results"
        ),
    ),
    graph_depth: int = Query(
        default=1,
        ge=1,
        le=3,
        description="How many CALLS hops to expand from each hit",
    ),
    max_related: int = Query(
        default=20,
        ge=1,
        le=100,
        description="Maximum related functions to return from the graph",
    ),
) -> SearchResponse:
    if expand_graph and not repo_path:
        raise HTTPException(
            status_code=400,
            detail="repo_path is required when expand_graph=true",
        )

    try:
        cfg = load_settings()
        resolved_repo = _resolve_path(repo_path) if repo_path else None
        payload = _get_search_graph().search(
            q,
            repo_path=resolved_repo,
            top_k=top_k,
            min_score=min_score,
            expand_graph=expand_graph,
            graph_depth=graph_depth,
            max_related=max_related,
        )
        rerank_applied = cfg.rerank_enabled and isinstance(
            create_rerank_service(cfg), CrossEncoderRerankService
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Search unavailable: {exc}",
        ) from exc

    return SearchResponse(
        query=q,
        rerank_applied=rerank_applied,
        graph_expanded=payload["graph_expanded"],
        results=payload["results"],
        related=payload["related"],
    )


@router.post("/ask", response_model=QueryResponse)
def ask_repository(request: QueryRequest) -> QueryResponse:
    if request.expand_graph and not request.repo_path:
        raise HTTPException(
            status_code=400,
            detail="repo_path is required when expand_graph=true",
        )

    try:
        resolved_repo = _resolve_path(request.repo_path) if request.repo_path else None
        payload = _get_ask().ask(
            request.question,
            repo_path=resolved_repo,
            top_k=request.top_k,
            min_score=request.min_score,
            expand_graph=request.expand_graph,
            graph_depth=request.graph_depth,
            max_related=request.max_related,
            include_source=request.include_source,
            prefer_llm=request.prefer_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ask unavailable: {exc}",
        ) from exc

    return QueryResponse(**payload)
