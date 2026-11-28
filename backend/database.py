"""SQLite engine and session management for the alert store.

One engine per process, initialised by :func:`init` (the application factory
calls it with ``config.settings.sqlalchemy_url``; tests point it at a
temporary file). Sessions are short-lived and synchronous; the async API
endpoints keep each session inside a single request.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend import models

_engine: Engine | None = None
_session_factory: sessionmaker | None = None


def init(url: str) -> Engine:
    """Bind this process to ``url`` and create every table."""
    global _engine, _session_factory
    _engine = create_engine(
        url,
        connect_args={"check_same_thread": False} if url.startswith("sqlite") else {},
    )
    _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)
    models.Base.metadata.create_all(_engine)
    _align_schema(_engine)
    return _engine


def _align_schema(engine: Engine) -> None:
    """Add model columns that tables created by an older version still lack.

    ``create_all`` never alters existing tables, so a database file kept across
    versions would otherwise fail with "no such column" on the first query.
    SQLite's ``ADD COLUMN`` appends nullable columns; older rows read as NULL.
    """
    inspector = inspect(engine)
    with engine.begin() as connection:
        for table in models.Base.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            present = {column["name"] for column in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in present or column.primary_key:
                    continue
                type_sql = column.type.compile(engine.dialect)
                connection.execute(text(f"ALTER TABLE {table.name} ADD COLUMN {column.name} {type_sql}"))


def engine() -> Engine:
    if _engine is None:
        raise RuntimeError("database not initialised; call backend.database.init first")
    return _engine


@contextmanager
def session_scope() -> Iterator[Session]:
    """One transactional session; commits on success, rolls back on error."""
    if _session_factory is None:
        raise RuntimeError("database not initialised; call backend.database.init first")
    session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency yielding a session inside one request."""
    with session_scope() as session:
        yield session


def reset() -> None:
    """Drop the binding (tests switch between temporary databases)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
