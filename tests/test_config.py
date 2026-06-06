from pathlib import Path

from backend.core.config import _ENV_FILE, load_settings


def test_env_file_points_at_project_root():
    assert _ENV_FILE.name == ".env"
    assert _ENV_FILE.parent.name == "repo-intelligence"


def test_load_settings_reads_rerank_flag_from_env_file():
    cfg = load_settings()
    assert isinstance(cfg.rerank_enabled, bool)
    if _ENV_FILE.exists():
        text = _ENV_FILE.read_text()
        if "RERANK_ENABLED=true" in text.replace(" ", ""):
            assert cfg.rerank_enabled is True
        elif "RERANK_ENABLED=false" in text.replace(" ", ""):
            assert cfg.rerank_enabled is False
