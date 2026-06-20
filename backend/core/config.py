from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Always load .env from repo-intelligence root (not process cwd).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Repo Intelligence"
    debug: bool = False
    database_url: str = (
        "postgresql+psycopg://repo_intelligence:repo_intelligence@localhost:5432/repo_intelligence"
    )
    database_enabled: bool = True

    redis_enabled: bool = True
    redis_url: str = "redis://localhost:6379/0"
    redis_ttl_seconds: int = 300

    neo4j_enabled: bool = True
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "repo_intelligence"
    neo4j_database: str = "neo4j"
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection_name: str = "functions"
    qdrant_timeout: int = 120
    embedding_model: str = "all-MiniLM-L6-v2"
    sparse_embedding_model: str = "Qdrant/bm25"
    hybrid_search_enabled: bool = True
    hybrid_prefetch_multiplier: int = 3

    rerank_enabled: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidate_multiplier: int = 4
    rerank_max_candidates: int = 50
    # When cross-encoder logits are nearly tied, blend with hybrid retrieval score.
    rerank_flat_span_threshold: float = 0.35
    rerank_retrieval_blend: float = 0.65

    search_graph_depth: int = 1
    search_graph_max_related: int = 20
    search_graph_candidate_multiplier: int = 2
    search_graph_boost_weight: float = 0.2
    search_graph_direct_boost_weight: float = 0.45
    search_graph_neighbor_factor: float = 0.8
    search_graph_distance_decay: float = 0.7
    search_graph_orphan_penalty: float = 0.12
    search_graph_min_promoted_score: float = 0.15

    # Function summaries for indexing (docstring | llm | auto)
    summary_provider: str = "auto"
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_app_name: str = "repo-intelligence"
    llm_model: str = "deepseek/deepseek-chat"
    llm_summary_batch_size: int = 8
    llm_timeout: int = 120

    # Query-time /ask: auto (Cursor if key, else OpenRouter), cursor, openrouter, none
    ask_provider: str = "cursor"
    ask_answer_model: str | None = None

    # Cursor SDK for /ask (uses CURSOR_API_KEY)
    cursor_api_key: str | None = None
    cursor_model: str = "composer-2.5"
    ask_cursor_enabled: bool = True
    # Routing: skip Cursor when retrieval signals clear these bars (lookup/explain only).
    ask_retrieval_confidence_threshold: float = 0.35
    ask_retrieval_min_score_gap: float = 0.08
    ask_graph_coherence_threshold: float = 0.6
    ask_min_source_score: float = 0.15


def load_settings() -> Settings:
    """Read settings from the project .env (call when env may have changed)."""
    return Settings()


settings = load_settings()
