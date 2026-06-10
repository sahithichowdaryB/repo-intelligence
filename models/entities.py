from pydantic import BaseModel, Field


class FunctionMetadata(BaseModel):
    name: str
    file_path: str
    start_line: int
    end_line: int
    docstring: str | None = None


class CodeChunk(BaseModel):
    id: str
    content: str
    file_path: str
    chunk_type: str = Field(description="e.g. function, class, module_summary")
    metadata: dict = Field(default_factory=dict)


class RepositoryMetadata(BaseModel):
    name: str
    root_path: str
    language: str | None = None
    file_count: int = 0


class FunctionVectorRecord(BaseModel):
    id: str
    function_name: str
    summary: str
    embedding: list[float]
    file_path: str
    sparse_indices: list[int] = Field(default_factory=list)
    sparse_values: list[float] = Field(default_factory=list)
    docstring: str | None = None
    calls: list[str] = Field(default_factory=list)
    file_hash: str | None = None
    repo_path: str | None = None
    line_start: int | None = None
    line_end: int | None = None
