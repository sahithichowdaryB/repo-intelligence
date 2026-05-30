from fastapi import FastAPI, Query

from backend.api.routes import router, search_functions
from models.schemas import SearchResponse

app = FastAPI(
    title="Repo Intelligence",
    description="AI-powered code intelligence and token optimization platform",
    version="0.1.0",
)

app.include_router(router)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "repo-intelligence", "status": "ok"}


