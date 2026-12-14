"""Postgres access for documents and chunks.

The store keeps a psycopg async connection pool. FastAPI opens it on lifespan
startup and closes it on shutdown, so request handlers borrow a connection
instead of serializing on one locked connection. Pool parameters are config,
because a pool that is too small stalls under concurrency and one that is too
large spends the database server's memory.

All SQL that touches embeddings lives in ``app.retrieval``. The store executes
the statement it is handed, which keeps the identical filter clause guarantee in
one visible place.

Driver imports stay inside ``open`` and ``_ensure_pool`` so importing this
module never requires psycopg, and offline tests that inject a fake store never
touch a socket.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from .retrieval import SearchPlan

logger = logging.getLogger(__name__)

DEFAULT_POOL_MIN_SIZE = 1
DEFAULT_POOL_MAX_SIZE = 10


class StoreUnavailable(RuntimeError):
    """Raised when Postgres or psycopg is not reachable."""


def to_pgvector(vector: Sequence[float]) -> str:
    """Render a Python vector as the text form pgvector accepts."""
    return "[" + ",".join(f"{float(value):.7f}" for value in vector) + "]"


@dataclass(frozen=True)
class HealthReport:
    postgres: str
    pgvector: str
    database: str = ""
    vector_version: str = ""
    pool: str = ""


@dataclass(frozen=True)
class UpsertOutcome:
    document_id: str
    created: bool
    changed: bool


@dataclass(frozen=True)
class DocumentRecord:
    external_key: str
    content_sha256: str
    title: str = ""
    source_type: str = "tender_doc"
    portal: str = ""
    region: str = ""
    trade_bucket: str = ""
    bid_number: str = ""
    closing_at: datetime | None = None
    url: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkRecord:
    chunk_index: int
    section_label: str
    content: str
    token_estimate: int
    embedding: Sequence[float]


class Store(Protocol):
    """Surface used by ingestion, retrieval and the HTTP layer."""

    async def health(self) -> HealthReport:
        ...

    async def close(self) -> None:
        ...

    async def find_document(self, external_key: str) -> dict[str, Any] | None:
        ...

    async def find_document_by_bid_number(self, bid_number: str) -> dict[str, Any] | None:
        ...

    async def list_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        ...

    async def upsert_document(self, document: DocumentRecord) -> UpsertOutcome:
        ...

    async def replace_chunks(
        self,
        document: DocumentRecord,
        document_id: str,
        chunks: Sequence[ChunkRecord],
    ) -> int:
        ...

    async def search(self, plan: SearchPlan) -> list[dict[str, Any]]:
        ...


_DOCUMENT_UPSERT_SQL = """
INSERT INTO documents (
    source_type, external_key, title, portal, region, trade_bucket, bid_number,
    closing_at, url, content_sha256, metadata
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
ON CONFLICT (external_key) DO UPDATE SET
    source_type = EXCLUDED.source_type,
    title = EXCLUDED.title,
    portal = EXCLUDED.portal,
    region = EXCLUDED.region,
    trade_bucket = EXCLUDED.trade_bucket,
    bid_number = EXCLUDED.bid_number,
    closing_at = EXCLUDED.closing_at,
    url = EXCLUDED.url,
    content_sha256 = EXCLUDED.content_sha256,
    metadata = EXCLUDED.metadata,
    updated_at = now()
WHERE documents.content_sha256 IS DISTINCT FROM EXCLUDED.content_sha256
RETURNING id::text AS id, (xmax = 0) AS created
"""

_CHUNK_INSERT_SQL = """
INSERT INTO chunks (
    document_id, chunk_index, section_label, content, token_estimate,
    embedding, region, portal, trade_bucket, closing_at
)
VALUES (%s, %s, %s, %s, %s, %s::vector, %s, %s, %s, %s)
"""


class PgVectorStore:
    """psycopg 3 connection pool implementation of the store protocol."""

    def __init__(
        self,
        dsn: str,
        *,
        connect_timeout_s: int = 5,
        statement_timeout_ms: int = 15000,
        min_size: int = DEFAULT_POOL_MIN_SIZE,
        max_size: int = DEFAULT_POOL_MAX_SIZE,
    ) -> None:
        self._dsn = dsn
        self._connect_timeout_s = connect_timeout_s
        self._statement_timeout_ms = statement_timeout_ms
        self._min_size = max(0, int(min_size))
        self._max_size = max(1, int(max_size))
        self._pool: Any | None = None
        self._pool_lock = asyncio.Lock()

    async def open(self) -> None:
        """Create and open the pool. A database that is down does not crash us.

        ``wait=True`` warms the minimum size once, so the first request does not
        pay the connect cost. A failure is logged and the pool keeps retrying in
        the background; ``/health`` reports the degraded state.
        """
        try:
            pool = await self._ensure_pool()
        except StoreUnavailable:
            raise
        try:
            await pool.open(wait=True, timeout=float(self._connect_timeout_s))
        except Exception as exc:
            logger.warning("connection pool is not ready: %s", _clean_error(exc))

    async def _ensure_pool(self) -> Any:
        if self._pool is not None:
            return self._pool
        async with self._pool_lock:
            if self._pool is not None:
                return self._pool
            try:
                from psycopg.rows import dict_row
                from psycopg_pool import AsyncConnectionPool
            except ImportError as exc:
                raise StoreUnavailable(
                    "psycopg and psycopg_pool are required. Run pip install -r requirements.txt"
                ) from exc
            self._pool = AsyncConnectionPool(
                conninfo=self._dsn,
                min_size=self._min_size,
                max_size=self._max_size,
                open=False,
                kwargs={
                    "autocommit": True,
                    "row_factory": dict_row,
                    "connect_timeout": self._connect_timeout_s,
                    # One round trip instead of a SET after every new connection.
                    "options": f"-c statement_timeout={int(self._statement_timeout_ms)}",
                },
            )
            return self._pool

    @asynccontextmanager
    async def _connection(self, action: str) -> AsyncIterator[Any]:
        """Borrow one pooled connection, mapping every failure to StoreUnavailable."""
        pool = await self._ensure_pool()
        try:
            async with pool.connection(timeout=float(self._connect_timeout_s + 5)) as connection:
                yield connection
        except StoreUnavailable:
            raise
        except Exception as exc:
            raise StoreUnavailable(f"{action} failed: {_clean_error(exc)}") from exc

    def _pool_status(self) -> str:
        if self._pool is None:
            return "closed"
        try:
            stats = self._pool.get_stats()
        except Exception:
            return "unknown"
        available = stats.get("pool_available", 0)
        total = stats.get("pool_size", 0)
        return f"{available} idle of {total} open, max {stats.get('pool_max', self._max_size)}"

    async def health(self) -> HealthReport:
        async with self._connection("Postgres health check") as connection:
            try:
                cursor = await connection.execute("SELECT current_database() AS database")
                row = await cursor.fetchone()
                cursor = await connection.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                )
                extension = await cursor.fetchone()
            except Exception as exc:
                raise StoreUnavailable(f"Postgres health check failed: {_clean_error(exc)}") from exc
        version = (extension or {}).get("extversion")
        return HealthReport(
            postgres="ok",
            pgvector=f"pgvector {version}" if version else "missing",
            database=(row or {}).get("database", ""),
            vector_version=version or "",
            pool=self._pool_status(),
        )

    async def close(self) -> None:
        pool, self._pool = self._pool, None
        if pool is None:
            return
        try:
            await pool.close()
        except Exception:
            logger.debug("connection pool close failed", exc_info=True)

    async def find_document(self, external_key: str) -> dict[str, Any] | None:
        async with self._connection("document lookup") as connection:
            cursor = await connection.execute(
                "SELECT id::text AS id, content_sha256 FROM documents WHERE external_key = %s",
                (external_key,),
            )
            return await cursor.fetchone()

    async def find_document_by_bid_number(self, bid_number: str) -> dict[str, Any] | None:
        """Latest indexed document for a bid number, addenda included."""
        async with self._connection("bid number lookup") as connection:
            cursor = await connection.execute(
                """
                SELECT
                    id::text AS document_id,
                    external_key,
                    title,
                    portal,
                    region,
                    trade_bucket,
                    bid_number,
                    closing_at,
                    url,
                    source_type
                FROM documents
                WHERE lower(bid_number) = lower(%s)
                ORDER BY updated_at DESC, created_at DESC
                LIMIT 1
                """,
                (bid_number.strip(),),
            )
            return await cursor.fetchone()

    async def list_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        """Every chunk of one document in reading order."""
        async with self._connection("chunk listing") as connection:
            cursor = await connection.execute(
                """
                SELECT
                    c.id::text AS chunk_id,
                    c.document_id::text AS document_id,
                    c.chunk_index,
                    c.section_label,
                    c.content,
                    d.bid_number,
                    d.title,
                    c.region,
                    c.trade_bucket,
                    c.closing_at
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.document_id::text = %s
                ORDER BY c.chunk_index
                """,
                (document_id,),
            )
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def upsert_document(self, document: DocumentRecord) -> UpsertOutcome:
        params = (
            document.source_type,
            document.external_key,
            document.title,
            document.portal,
            document.region,
            document.trade_bucket,
            document.bid_number,
            document.closing_at,
            document.url,
            document.content_sha256,
            json.dumps(dict(document.metadata), default=str),
        )
        async with self._connection("document upsert") as connection:
            cursor = await connection.execute(_DOCUMENT_UPSERT_SQL, params)
            row = await cursor.fetchone()
            if row is not None:
                return UpsertOutcome(
                    document_id=row["id"], created=bool(row["created"]), changed=True
                )
            cursor = await connection.execute(
                "SELECT id::text AS id FROM documents WHERE external_key = %s",
                (document.external_key,),
            )
            existing = await cursor.fetchone()
        if existing is None:
            raise StoreUnavailable("document upsert returned no row and the row is missing")
        return UpsertOutcome(document_id=existing["id"], created=False, changed=False)

    async def replace_chunks(
        self,
        document: DocumentRecord,
        document_id: str,
        chunks: Sequence[ChunkRecord],
    ) -> int:
        rows = [
            (
                document_id,
                chunk.chunk_index,
                chunk.section_label,
                chunk.content,
                chunk.token_estimate,
                to_pgvector(chunk.embedding),
                document.region,
                document.portal,
                document.trade_bucket,
                document.closing_at,
            )
            for chunk in chunks
        ]
        async with self._connection("chunk write") as connection:
            async with connection.transaction():
                await connection.execute(
                    "DELETE FROM chunks WHERE document_id = %s", (document_id,)
                )
                if rows:
                    async with connection.cursor() as cursor:
                        await cursor.executemany(_CHUNK_INSERT_SQL, rows)
        return len(rows)

    async def search(self, plan: SearchPlan) -> list[dict[str, Any]]:
        async with self._connection("search") as connection:
            cursor = await connection.execute(plan.sql, list(plan.params))
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]


def _clean_error(exc: BaseException) -> str:
    """Keep the first line of a driver error and never leak credentials."""
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    for marker in ("password=", "user="):
        if marker in text:
            prefix = text.split(marker)[0]
            text = prefix + marker + "***"
    return text[:300]


def build_store(settings) -> PgVectorStore:
    return PgVectorStore(
        settings.postgres_dsn,
        connect_timeout_s=settings.postgres_connect_timeout_s,
        statement_timeout_ms=settings.postgres_statement_timeout_ms,
        min_size=getattr(settings, "postgres_pool_min_size", DEFAULT_POOL_MIN_SIZE),
        max_size=getattr(settings, "postgres_pool_max_size", DEFAULT_POOL_MAX_SIZE),
    )
