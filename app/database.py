"""PostgreSQL helpers: schema creation and chunk/run persistence."""

from contextlib import contextmanager

import psycopg2
import psycopg2.extras
import structlog

from .config import Settings

log = structlog.get_logger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ingest_runs (
    id          SERIAL PRIMARY KEY,
    object_name TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'processing',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    elapsed_ms  INTEGER,
    error       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id          SERIAL PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES ingest_runs(id) ON DELETE CASCADE,
    object_name TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    char_start  INTEGER NOT NULL,
    chunk_text  TEXT NOT NULL,
    chroma_id   TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_object ON document_chunks (object_name);
CREATE INDEX IF NOT EXISTS idx_chunks_run ON document_chunks (run_id);
"""


class Database:
    def __init__(self, config: Settings) -> None:
        self.dsn = config.postgres_dsn

    @contextmanager
    def connection(self):
        conn = psycopg2.connect(self.dsn)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ping(self) -> bool:
        try:
            with self.connection() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
            return True
        except psycopg2.Error:
            return False

    def create_schema(self) -> None:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
        log.info("schema_ready")

    def create_run(self, object_name: str) -> int:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO ingest_runs (object_name, status) VALUES (%s, 'processing') RETURNING id",
                (object_name,),
            )
            return cur.fetchone()[0]

    def finish_run(self, run_id: int, chunk_count: int, elapsed_ms: int) -> None:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE ingest_runs SET status='completed', chunk_count=%s, elapsed_ms=%s WHERE id=%s",
                (chunk_count, elapsed_ms, run_id),
            )

    def fail_run(self, run_id: int, error: str) -> None:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE ingest_runs SET status='failed', error=%s WHERE id=%s",
                (error[:2000], run_id),
            )

    def insert_chunks(self, run_id: int, object_name: str, chunks: list[dict]) -> None:
        rows = [
            (run_id, object_name, c["index"], c["char_start"], c["text"], c["chroma_id"])
            for c in chunks
        ]
        with self.connection() as conn, conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                """INSERT INTO document_chunks
                   (run_id, object_name, chunk_index, char_start, chunk_text, chroma_id)
                   VALUES %s""",
                rows,
            )

    def list_runs(self, limit: int = 100) -> list[dict]:
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    "SELECT * FROM ingest_runs ORDER BY id DESC LIMIT %s", (limit,)
                )
                return [dict(r) for r in cur.fetchall()]

    def get_run(self, run_id: int) -> dict | None:
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute("SELECT * FROM ingest_runs WHERE id=%s", (run_id,))
                row = cur.fetchone()
                return dict(row) if row else None

    def completed_object_names(self) -> set[str]:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT DISTINCT object_name FROM ingest_runs WHERE status='completed'")
            return {r[0] for r in cur.fetchall()}

    def chroma_ids_for_run(self, run_id: int) -> list[str]:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT chroma_id FROM document_chunks WHERE run_id=%s", (run_id,))
            return [r[0] for r in cur.fetchall()]

    def delete_run(self, run_id: int) -> None:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM ingest_runs WHERE id=%s", (run_id,))
