from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from models.schemas import (
    DependenciesResponse,
    GraphBuildRequest,
    GraphResponse,
    IngestRequest,
    IndexResponse,
    ParseRequest,
    ScanResponse,
    SearchResponse,
)
from services import (
    DependencyGraphService,
    IndexService,
    PythonParserService,
    RepositoryScannerService,
    SearchService,
)

router = APIRouter(prefix="/api/v1", tags=["api"])

_scanner = RepositoryScannerService()
_parser = PythonParserService()
_search: SearchService | None = None
_index: IndexService | None = None
_graph: DependencyGraphService | None = None
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _get_search() -> SearchService:
    global _search
    if _search is None:
        _search = SearchService()
    return _search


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


def _resolve_path(path: str) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = (_PROJECT_ROOT / resolved).resolve()
    return resolved


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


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
) -> SearchResponse:
    try:
        results = _get_search().search(q, top_k=top_k, min_score=min_score)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Search unavailable: {exc}",
        ) from exc

    return SearchResponse(query=q, results=results)
