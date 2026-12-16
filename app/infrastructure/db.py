import logging
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

log = logging.getLogger("face.db")


def run_migrations(database_url: str, directory: str = "migrations") -> None:
    """Idempotent: every migration uses IF NOT EXISTS."""
    files = sorted(Path(directory).glob("*.sql"))
    with psycopg.connect(database_url, autocommit=True) as conn:
        for f in files:
            conn.execute(f.read_text())
            log.info("applied migration %s", f.name)


def create_pool(database_url: str) -> ConnectionPool:
    return ConnectionPool(database_url, min_size=1, max_size=10,
                          configure=register_vector, open=True)
