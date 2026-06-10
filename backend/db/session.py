from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import load_settings
from backend.db.models import Base

_engine = None
_SessionLocal: sessionmaker[Session] | None = None


def _get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        _engine = create_engine(
            load_settings().database_url,
            pool_pre_ping=True,
        )
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _engine


def init_db() -> None:
    """Create tables when database integration is enabled."""
    if not load_settings().database_enabled:
        return
    Base.metadata.create_all(bind=_get_engine())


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
