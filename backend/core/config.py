from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "Repo Intelligence"
    debug: bool = False
    database_url: str = (
        "postgresql://repo_intelligence:repo_intelligence@localhost:5432/repo_intelligence"
    )
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection_name: str = "functions"
    qdrant_timeout: int = 120
    embedding_model: str = "all-MiniLM-L6-v2"
    sparse_embedding_model: str = "Qdrant/bm25"
    hybrid_search_enabled: bool = True
    hybrid_prefetch_multiplier: int = 3

    # Function summaries for indexing (docstring | llm | auto)
    summary_provider: str = "auto"
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_app_name: str = "repo-intelligence"
    llm_model: str = "deepseek/deepseek-chat"
    llm_summary_batch_size: int = 8
    llm_timeout: int = 120


settings = Settings()
