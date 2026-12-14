"""Ingestion from the Bid Radar SQLite store and from raw tender documents.

Two entry points:

``sync_from_bids_db`` opens ``data/bids.db`` read only, renders each bid into a
clean structured text document, skips rows whose ``content_sha256`` is already
indexed, and writes documents plus embedded chunks for everything new or
changed.

``ingest_document`` is the generic path for tender PDFs or text that a scraper
already extracted. It is idempotent on ``(external_key, content_sha256)``.

The SQLite file is only ever opened with ``?mode=ro``. Nothing in this module
opens it for writing, and no file inside the bid-radar project is modified.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_document
from .db import ChunkRecord, DocumentRecord, Store
from .embeddings import Embedder, EmbeddingError

logger = logging.getLogger(__name__)

BID_TABLE = "bids"
EMBEDDING_DIMS = 384


@dataclass
class SyncReport:
    sqlite_path: str
    scanned: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    chunks_written: int = 0


@dataclass
class IngestReport:
    document_id: str
    chunks: int
    skipped: bool
    content_sha256: str


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_closing_at(value: Any) -> datetime | None:
    """Parse the ISO timestamps stored by Bid Radar, tolerating blanks."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        logger.debug("unparsable closing_at value: %r", value)
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _clean_value(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def render_bid_document(row: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Render one Bid Radar row as structured text.

    Returns ``(title, text, metadata)``. The text carries the closing timestamp
    on purpose: a changed closing date changes the hash and reindexes the bid.
    """
    title = _clean_value(row.get("title")) or "Untitled tender"
    portal = _clean_value(row.get("portal"))
    region = _clean_value(row.get("region"))
    trade_bucket = _clean_value(row.get("trade_bucket"))
    bid_number = _clean_value(row.get("bid_number"))
    classification = _clean_value(row.get("classification"))
    bid_type = _clean_value(row.get("bid_type"))
    status = _clean_value(row.get("status"))
    closing_at = _clean_value(row.get("closing_at"))
    closing_text = _clean_value(row.get("closing_text"))
    url = _clean_value(row.get("url"))
    description = str(row.get("description") or "").strip()
    categories = _clean_value(row.get("categories"))

    lines: list[str] = [f"# {title}", "", "## Bid summary", ""]
    for label, value in (
        ("Bid number", bid_number),
        ("Portal", portal),
        ("Region", region),
        ("Trade bucket", trade_bucket),
        ("Classification", classification),
        ("Bid type", bid_type),
        ("Status", status),
        ("Closes", closing_at),
        ("Closing text", closing_text),
        ("URL", url),
        ("Categories", categories),
    ):
        if value:
            lines.append(f"{label}: {value}")
    if description:
        lines.extend(["", "## Scope of work", "", description])
    if categories:
        lines.extend(["", "## Categories", "", categories])

    text = "\n".join(lines).strip() + "\n"
    metadata = {
        "portal": portal,
        "region": region,
        "trade_bucket": trade_bucket,
        "bid_number": bid_number,
        "bid_id": _clean_value(row.get("bid_id")),
        "classification": classification,
        "bid_type": bid_type,
        "status": status,
        "closing_at": closing_at,
        "closing_text": closing_text,
        "url": url,
        "categories": categories,
        "first_seen": _clean_value(row.get("first_seen")),
        "last_seen": _clean_value(row.get("last_seen")),
    }
    return title, text, metadata


def open_bids_db_read_only(path: str | Path) -> sqlite3.Connection:
    """Open the Bid Radar SQLite file in read only mode."""
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")
    uri = f"file:{resolved.resolve().as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=5.0)
    connection.row_factory = sqlite3.Row
    return connection


def read_bids(sqlite_path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read every bid row. Read only, no writes, no schema changes."""
    connection = open_bids_db_read_only(sqlite_path)
    try:
        query = f"SELECT * FROM {BID_TABLE} ORDER BY portal, bid_id"
        if limit is not None:
            query += f" LIMIT {int(limit)}"
        rows = [dict(row) for row in connection.execute(query)]
    finally:
        connection.close()
    return rows


async def _embed_chunks(
    embedder: Embedder,
    chunks: Sequence[Any],
    *,
    batch_size: int,
) -> list[ChunkRecord]:
    texts = [chunk.content for chunk in chunks]
    vectors: list[list[float]] = []
    for start in range(0, len(texts), max(1, batch_size)):
        batch = texts[start : start + max(1, batch_size)]
        vectors.extend(await asyncio.to_thread(embedder.embed_documents, batch))
    if len(vectors) != len(texts):
        raise EmbeddingError(
            f"embedder returned {len(vectors)} vectors for {len(texts)} chunks"
        )
    records: list[ChunkRecord] = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        if len(vector) != EMBEDDING_DIMS:
            raise EmbeddingError(
                f"embedding has {len(vector)} dimensions, schema expects {EMBEDDING_DIMS}"
            )
        records.append(
            ChunkRecord(
                chunk_index=chunk.chunk_index,
                section_label=chunk.section_label,
                content=chunk.content,
                token_estimate=chunk.token_estimate,
                embedding=vector,
            )
        )
    return records


async def sync_from_bids_db(
    sqlite_path: str | Path,
    *,
    store: Store,
    embedder: Embedder,
    limit: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    batch_size: int = 32,
) -> SyncReport:
    """Upsert every new or changed bid row and its chunks."""
    resolved = str(Path(sqlite_path).expanduser().resolve())
    rows = read_bids(resolved, limit=limit)
    report = SyncReport(sqlite_path=resolved, scanned=len(rows))

    for row in rows:
        title, text, metadata = render_bid_document(row)
        sha = content_sha256(text)
        external_key = f"{_clean_value(row.get('portal'))}:{_clean_value(row.get('bid_id'))}"
        existing = await store.find_document(external_key)
        if existing is not None and existing.get("content_sha256") == sha:
            report.unchanged += 1
            continue

        document = DocumentRecord(
            external_key=external_key,
            content_sha256=sha,
            title=title,
            source_type="bid_radar",
            portal=metadata["portal"],
            region=metadata["region"],
            trade_bucket=metadata["trade_bucket"],
            bid_number=metadata["bid_number"],
            closing_at=parse_closing_at(metadata["closing_at"]),
            url=metadata["url"],
            metadata=metadata,
        )
        outcome = await store.upsert_document(document)
        if not outcome.changed:
            report.unchanged += 1
            continue

        chunks = chunk_document(
            text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            default_label="Bid summary",
        )
        records = await _embed_chunks(embedder, chunks, batch_size=batch_size)
        written = await store.replace_chunks(document, outcome.document_id, records)
        report.chunks_written += written
        if outcome.created:
            report.inserted += 1
        else:
            report.updated += 1

    return report


async def ingest_document(
    *,
    external_key: str,
    title: str,
    text: str,
    metadata: Mapping[str, Any] | None,
    store: Store,
    embedder: Embedder,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    batch_size: int = 32,
) -> IngestReport:
    """Idempotent upsert of one tender document and its chunks."""
    if not external_key.strip():
        raise ValueError("external_key must not be empty")
    if not text.strip():
        raise ValueError("text must not be empty")

    metadata = dict(metadata or {})
    sha = content_sha256(text)
    existing = await store.find_document(external_key)
    if existing is not None and existing.get("content_sha256") == sha:
        return IngestReport(
            document_id=str(existing.get("id", "")),
            chunks=0,
            skipped=True,
            content_sha256=sha,
        )

    document = DocumentRecord(
        external_key=external_key,
        content_sha256=sha,
        title=title,
        source_type=str(metadata.get("source_type") or "tender_doc"),
        portal=str(metadata.get("portal") or ""),
        region=str(metadata.get("region") or ""),
        trade_bucket=str(metadata.get("trade_bucket") or ""),
        bid_number=str(metadata.get("bid_number") or ""),
        closing_at=parse_closing_at(metadata.get("closing_at")),
        url=str(metadata.get("url") or ""),
        metadata=metadata,
    )
    outcome = await store.upsert_document(document)
    if not outcome.changed:
        return IngestReport(
            document_id=outcome.document_id,
            chunks=0,
            skipped=True,
            content_sha256=sha,
        )

    chunks = chunk_document(
        text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        default_label=title,
    )
    records = await _embed_chunks(embedder, chunks, batch_size=batch_size)
    written = await store.replace_chunks(document, outcome.document_id, records)
    return IngestReport(
        document_id=outcome.document_id,
        chunks=written,
        skipped=False,
        content_sha256=sha,
    )
