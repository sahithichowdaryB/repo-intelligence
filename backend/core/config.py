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


settings = Settings()
