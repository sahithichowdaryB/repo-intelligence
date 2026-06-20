import logging
from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import load_settings
from backend.db.models import Base

logger = logging.getLogger(__name__)

_engine = None
_SessionLocal: sessionmaker[Session] | None = None


def _normalize_database_url(url: str) -> str:
    """Use psycopg v3 (project dependency) instead of SQLAlchemy's psycopg2 default."""
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    return url


def _get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        _engine = create_engine(
            _normalize_database_url(load_settings().database_url),
            pool_pre_ping=True,
        )
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _engine


def init_db() -> None:
    """Create tables when database integration is enabled."""
    if not load_settings().database_enabled:
        return
    try:
        Base.metadata.create_all(bind=_get_engine())
    except Exception as exc:
        logger.warning("Database init skipped (is Postgres running?): %s", exc)


@contextmanager
def get_session() -> Generator[Session, None, None]:
    if not load_settings().database_enabled:
        raise RuntimeError("Database is disabled")
    if _SessionLocal is None:
        _get_engine()
    assert _SessionLocal is not None
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
