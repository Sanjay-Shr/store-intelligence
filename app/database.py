"""
Database infrastructure for the Store Intelligence API.

Hackathon requirements supported:
    - Docker/local SQLite persistence.
    - Idempotent event ingestion using a unique event_id constraint.
    - POS transaction storage for 5-minute conversion correlation.
    - Graceful database degradation helpers for HTTP 503 responses.
    - Startup-safe schema creation with indexes for metrics/funnel/health queries.

This module intentionally contains database/session infrastructure only.
ORM table definitions are imported from app.models inside init_db() to avoid
circular imports during application startup.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.errors import DatabaseUnavailableError
from app.logging_config import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


# -----------------------------------------------------------------------------
# Engine creation
# -----------------------------------------------------------------------------

def _is_sqlite_memory(database_url: str) -> bool:
    """Return True when DB URL points to in-memory SQLite."""
    normalized = database_url.strip().lower()
    return normalized in {"sqlite://", "sqlite:///:memory:", "sqlite+pysqlite:///:memory:"}


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Create parent directory for file-based SQLite databases."""
    try:
        url = make_url(database_url)
    except Exception:
        return

    if not url.drivername.startswith("sqlite"):
        return

    database = url.database
    if not database or database == ":memory:":
        return

    db_path = Path(database)
    if not db_path.is_absolute():
        db_path = settings.project_root / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)


def create_database_engine(database_url: str | None = None) -> Engine:
    """
    Create SQLAlchemy engine with SQLite-safe production defaults.

    For this hackathon SQLite is explicitly acceptable. The configuration still
    uses pool pre-ping, timeout, foreign keys and WAL where possible to behave
    robustly under API + pipeline usage.
    """
    url = database_url or settings.database_url
    _ensure_sqlite_parent_dir(url)

    connect_args: dict[str, object] = {}
    engine_kwargs: dict[str, object] = {
        "future": True,
        "pool_pre_ping": bool(settings.db_pool_pre_ping),
    }

    if url.startswith("sqlite"):
        connect_args.update(
            {
                "check_same_thread": False,
                "timeout": int(settings.sqlite_connect_timeout_seconds),
            }
        )
        engine_kwargs["connect_args"] = connect_args

        if _is_sqlite_memory(url):
            engine_kwargs["poolclass"] = StaticPool

    engine = create_engine(url, **engine_kwargs)
    _register_sqlite_pragmas(engine)
    return engine


def _register_sqlite_pragmas(engine: Engine) -> None:
    """Register SQLite PRAGMA settings for reliability and performance."""
    if not engine.url.drivername.startswith("sqlite"):
        return

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        try:
            if settings.sqlite_enable_foreign_keys:
                cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA temp_store=MEMORY")
            cursor.execute("PRAGMA busy_timeout=30000")
        finally:
            cursor.close()


engine: Engine = create_database_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False, future=True)


# -----------------------------------------------------------------------------
# Session lifecycle
# -----------------------------------------------------------------------------

def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that yields a database session.

    Any SQLAlchemy failure is transformed into a structured 503-compatible
    application error rather than leaking raw exceptions to API clients.
    """
    db = SessionLocal()
    try:
        yield db
    except OperationalError as exc:
        db.rollback()
        logger.exception("database_operational_error")
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("database_sqlalchemy_error")
        raise DatabaseUnavailableError("Database operation failed.", original_error=exc) from exc
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """
    Context-managed database session for scripts/pipeline/tests.

    Commits on success, rolls back on failure, always closes the session.
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except OperationalError as exc:
        db.rollback()
        logger.exception("database_operational_error_in_session_scope")
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("database_sqlalchemy_error_in_session_scope")
        raise DatabaseUnavailableError("Database operation failed.", original_error=exc) from exc
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def commit_or_rollback(db: Session) -> None:
    """Commit a session or rollback with a database-specific structured error."""
    try:
        db.commit()
    except OperationalError as exc:
        db.rollback()
        logger.exception("database_commit_operational_error")
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("database_commit_sqlalchemy_error")
        raise DatabaseUnavailableError("Database commit failed.", original_error=exc) from exc


# -----------------------------------------------------------------------------
# Schema lifecycle / health checks
# -----------------------------------------------------------------------------

def init_db() -> None:
    """
    Create all database tables and indexes.

    Importing app.models here ensures ORM classes are registered on Base.metadata
    without creating circular imports at module load time.
    """
    try:
        import app.models  # noqa: F401  # pylint: disable=unused-import,import-outside-toplevel

        Base.metadata.create_all(bind=engine)
        logger.info(
            "database_initialized",
            extra={
                "database_url_safe": safe_database_url(),
                "table_count": len(Base.metadata.tables),
            },
        )
    except OperationalError as exc:
        logger.exception("database_initialization_operational_error")
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        logger.exception("database_initialization_sqlalchemy_error")
        raise DatabaseUnavailableError("Database initialization failed.", original_error=exc) from exc


def dispose_engine() -> None:
    """Dispose active database connections. Useful for tests and shutdown."""
    engine.dispose()
    logger.info("database_engine_disposed")


def check_database_health() -> dict[str, object]:
    """
    Return a structured database health report.

    This is used by GET /health and smoke tests. It never exposes credentials.
    """
    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT 1 AS ok"))
            value = result.scalar_one()
        return {
            "status": "ok" if value == 1 else "degraded",
            "engine": engine.url.drivername,
            "database_url_safe": safe_database_url(),
            "message": "Database connectivity check passed." if value == 1 else "Unexpected health query result.",
        }
    except OperationalError as exc:
        logger.exception("database_health_operational_error")
        return {
            "status": "unavailable",
            "engine": engine.url.drivername,
            "database_url_safe": safe_database_url(),
            "message": "Database connectivity check failed.",
            "error_type": exc.__class__.__name__,
        }
    except SQLAlchemyError as exc:
        logger.exception("database_health_sqlalchemy_error")
        return {
            "status": "unavailable",
            "engine": engine.url.drivername,
            "database_url_safe": safe_database_url(),
            "message": "Database health query failed.",
            "error_type": exc.__class__.__name__,
        }


def assert_database_available() -> None:
    """Raise DatabaseUnavailableError if health check fails."""
    health = check_database_health()
    if health.get("status") != "ok":
        raise DatabaseUnavailableError(str(health.get("message", "Database unavailable.")))


def safe_database_url() -> str:
    """
    Return a redacted database URL for diagnostics/logging.

    SQLite URLs are safe. For other DBs, password is hidden.
    """
    try:
        url = make_url(settings.database_url)
        if url.password:
            return str(url.set(password="***REDACTED***"))
        return str(url)
    except Exception:
        return "<invalid database url>"


def reset_database_for_tests() -> None:
    """
    Drop and recreate all tables.

    Intended for local tests only. Application code should not call this during
    normal runtime.
    """
    import app.models  # noqa: F401  # pylint: disable=unused-import,import-outside-toplevel

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    logger.info("database_reset_for_tests", extra={"table_count": len(Base.metadata.tables)})
