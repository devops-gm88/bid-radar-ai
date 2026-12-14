"""Shared offline test doubles.

Everything here runs with no network, no Postgres, no model download and no API
key. ``FakeStore`` implements the same store protocol as the Postgres store and
applies filters in Python so retrieval tests can assert filter behaviour
end to end. SQL string correctness is asserted separately in test_retrieval.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import (
    ChunkRecord,
    DocumentRecord,
    HealthReport,
    StoreUnavailable,
    UpsertOutcome,
)
from app.embeddings import DeterministicHashEmbedder
from app.ingest import ingest_document
from app.llm import Completion
from app.main import create_app
from app.reranker import NullReranker
from app.retrieval import STOPWORDS
from app.schemas import Usage

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class FakeStore:
    """In-memory store with the same async surface as PgVectorStore."""

    def __init__(self, *, healthy: bool = True, pgvector_missing: bool = False) -> None:
        self.healthy = healthy
        self.pgvector_missing = pgvector_missing
        self.documents: dict[str, dict[str, Any]] = {}
        self.chunks: list[dict[str, Any]] = []
        self.search_calls: list[Any] = []
        self._sequence = 0

    async def health(self) -> HealthReport:
        if not self.healthy:
            raise StoreUnavailable("cannot connect to Postgres: connection refused")
        if self.pgvector_missing:
            return HealthReport(postgres="ok", pgvector="missing", database="bidradar")
        return HealthReport(
            postgres="ok", pgvector="pgvector 0.8.0", database="bidradar", vector_version="0.8.0"
        )

    async def close(self) -> None:
        return None

    async def find_document(self, external_key: str) -> dict[str, Any] | None:
        existing = self.documents.get(external_key)
        if existing is None:
            return None
        return {"id": existing["id"], "content_sha256": existing["content_sha256"]}

    async def find_document_by_bid_number(self, bid_number: str) -> dict[str, Any] | None:
        target = bid_number.strip().lower()
        for existing in reversed(list(self.documents.values())):
            record = existing["record"]
            if str(record.bid_number or "").strip().lower() != target:
                continue
            return {
                "document_id": existing["id"],
                "external_key": record.external_key,
                "title": record.title,
                "portal": record.portal,
                "region": record.region,
                "trade_bucket": record.trade_bucket,
                "bid_number": record.bid_number,
                "closing_at": record.closing_at,
                "url": record.url,
                "source_type": record.source_type,
            }
        return None

    async def list_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        rows = [row for row in self.chunks if row["document_id"] == document_id]
        rows.sort(key=lambda row: row["chunk_index"])
        return [
            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "chunk_index": row["chunk_index"],
                "section_label": row["section_label"],
                "content": row["content"],
                "bid_number": row["bid_number"],
                "title": row["title"],
                "region": row["region"],
                "trade_bucket": row["trade_bucket"],
                "closing_at": row["closing_at"],
            }
            for row in rows
        ]

    async def upsert_document(self, document: DocumentRecord) -> UpsertOutcome:
        existing = self.documents.get(document.external_key)
        if existing is None:
            self._sequence += 1
            document_id = f"doc-{self._sequence}"
            self.documents[document.external_key] = {
                "id": document_id,
                "content_sha256": document.content_sha256,
                "record": document,
            }
            return UpsertOutcome(document_id=document_id, created=True, changed=True)
        if existing["content_sha256"] == document.content_sha256:
            return UpsertOutcome(document_id=existing["id"], created=False, changed=False)
        existing["content_sha256"] = document.content_sha256
        existing["record"] = document
        return UpsertOutcome(document_id=existing["id"], created=False, changed=True)

    async def replace_chunks(
        self,
        document: DocumentRecord,
        document_id: str,
        chunks: Sequence[ChunkRecord],
    ) -> int:
        self.chunks = [row for row in self.chunks if row["document_id"] != document_id]
        for chunk in chunks:
            self.chunks.append(
                {
                    "chunk_id": f"{document_id}:{chunk.chunk_index}",
                    "document_id": document_id,
                    "content": chunk.content,
                    "section_label": chunk.section_label,
                    "chunk_index": chunk.chunk_index,
                    "embedding": list(chunk.embedding),
                    "region": document.region,
                    "portal": document.portal,
                    "trade_bucket": document.trade_bucket,
                    "source_type": document.source_type,
                    "closing_at": document.closing_at,
                    "bid_number": document.bid_number,
                    "title": document.title,
                }
            )
        return len(chunks)

    def _row_matches(self, row: dict[str, Any], filters: Any) -> bool:
        if filters.region and row.get("region") != filters.region:
            return False
        if filters.portal and row.get("portal") != filters.portal:
            return False
        if filters.trade_bucket and row.get("trade_bucket") != filters.trade_bucket:
            return False
        if filters.source_type and row.get("source_type") != filters.source_type:
            return False
        if filters.open_only:
            closing = row.get("closing_at")
            if closing is None or closing <= datetime.now(UTC):
                return False
        return True

    async def search(self, plan) -> list[dict[str, Any]]:
        self.search_calls.append(plan)
        filters = plan.filters
        rows = [row for row in self.chunks if self._row_matches(row, filters)]
        scored: list[tuple[float, dict[str, Any]]] = []
        if plan.kind == "vector":
            query_vector = [float(value) for value in json.loads(plan.params[0])]
            for row in rows:
                vector = row["embedding"]
                score = sum(a * b for a, b in zip(query_vector, vector, strict=True))
                scored.append((score, row))
        else:
            query = str(plan.params[0])
            # Mirror Postgres: the query arrives already sanitized as OR-ed
            # terms, and stopwords never take part in the match.
            query_tokens = {token for token in _tokens(query) if token not in STOPWORDS}
            for row in rows:
                content_tokens = _tokens(row["content"] + " " + row["section_label"])
                overlap = sum(1 for token in query_tokens if token in content_tokens)
                if overlap:
                    scored.append((overlap / (len(query_tokens) ** 0.5), row))
        scored.sort(key=lambda item: (-item[0], item[1]["chunk_id"]))
        return [
            {key: value for key, value in row.items() if key != "embedding"}
            for _, row in scored[: plan.limit]
        ]


class ScriptedLLM:
    """Chat model double. With no payload it cites the first context chunk."""

    def __init__(
        self,
        payload: dict[str, Any] | None = None,
        *,
        tokens: Sequence[str] = ("The bid bond is five percent (5%) of the total bid price.",),
        fail: bool = False,
    ) -> None:
        self.payload = payload
        self.tokens = list(tokens)
        self.fail = fail
        self.calls: list[tuple[str, str, str]] = []

    async def complete(self, *, system: str, user: str) -> Completion:
        self.calls.append(("complete", system, user))
        if self.fail:
            raise RuntimeError("upstream exploded")
        payload = self.payload if self.payload is not None else self._auto_payload(user)
        return Completion(
            text=json.dumps(payload),
            prompt_tokens=321,
            completion_tokens=45,
            model="fake-chat-v1",
        )

    async def stream(self, *, system: str, user: str):
        self.calls.append(("stream", system, user))
        for token in self.tokens:
            yield ("token", token)
        yield ("usage", Usage(prompt_tokens=210, completion_tokens=len(self.tokens), model="fake-chat-v1"))

    @staticmethod
    def _auto_payload(user: str) -> dict[str, Any]:
        blocks = [block for block in user.split("\n\n") if block.startswith("[chunk_id=")]
        if not blocks:
            return {"status": "insufficient_evidence", "answer": "No context.", "citations": []}
        block = blocks[-1]
        header, _, body = block.partition("\n")
        chunk_id = header.split("chunk_id=", 1)[1].split(" ", 1)[0]
        sentence = re.split(r"(?<=[.!?])\s+", body.strip())[0]
        return {
            "status": "answered",
            "answer": sentence,
            "citations": [{"chunk_id": chunk_id, "quote": sentence}],
        }


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "llm_model": "fake-chat-v1",
        "embedding_provider": "deterministic",
        "rerank_enabled": False,
        "chunk_size": 800,
        "chunk_overlap": 120,
        # Offline tests never write into the project cache; a test that checks
        # tracing points trace_log_path at tmp_path.
        "trace_log_path": None,
        # The limiter is off by default so unrelated tests never trip it; the
        # security tests set an explicit limit.
        "rate_limit_per_minute": 0,
    }
    values.update(overrides)
    return Settings(**values)


def load_fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def corpus_documents() -> list[dict[str, Any]]:
    return [
        {
            "external_key": "halton-rfq-26-118",
            "title": "RFQ-26-118 Watermain Replacement on Bronte Road",
            "fixture": "halton_rfq_26_118_watermain.md",
            "metadata": {
                "portal": "Halton Region",
                "region": "halton",
                "trade_bucket": "paving_sitework",
                "bid_number": "RFQ-26-118",
                "closing_at": "2027-01-14T19:00:00Z",
                "url": "https://example.gov.on.ca/halton/rfq-26-118",
                "source_type": "tender_doc",
            },
        },
        {
            "external_key": "halton-rfq-26-118-addendum-1",
            "title": "Addendum No. 1 to RFQ-26-118",
            "fixture": "halton_rfq_26_118_addendum_1.md",
            "metadata": {
                "portal": "Halton Region",
                "region": "halton",
                "trade_bucket": "paving_sitework",
                "bid_number": "RFQ-26-118",
                "closing_at": "2027-01-14T19:00:00Z",
                "url": "https://example.gov.on.ca/halton/rfq-26-118",
                "source_type": "tender_doc",
            },
        },
        {
            "external_key": "mississauga-rfp-2026-221",
            "title": "RFP 2026-221 City Centre Electrical Panel Upgrade",
            "fixture": "mississauga_rfp_2026_221_electrical.md",
            "metadata": {
                "portal": "Mississauga",
                "region": "peel",
                "trade_bucket": "electrical",
                "bid_number": "RFP 2026-221",
                "closing_at": "2027-02-05T21:00:00Z",
                "url": "https://example.gov.on.ca/mississauga/rfp-2026-221",
                "source_type": "tender_doc",
            },
        },
    ]


def ingest_corpus(store: FakeStore, embedder: Any, *, chunk_size: int = 800) -> None:
    async def run() -> None:
        for document in corpus_documents():
            await ingest_document(
                external_key=document["external_key"],
                title=document["title"],
                text=load_fixture(document["fixture"]),
                metadata=document["metadata"],
                store=store,
                embedder=embedder,
                chunk_size=chunk_size,
                chunk_overlap=120,
            )

    asyncio.run(run())


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """Fail loudly if any test tries to open a socket."""
    import socket

    def guard(*args, **kwargs):
        raise AssertionError("network access is not allowed in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


@pytest.fixture
def embedder() -> DeterministicHashEmbedder:
    return DeterministicHashEmbedder()


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def corpus_store(store: FakeStore, embedder: DeterministicHashEmbedder) -> FakeStore:
    ingest_corpus(store, embedder)
    return store


@pytest.fixture
def client_factory(embedder: DeterministicHashEmbedder):
    def factory(
        *,
        store: FakeStore | None = None,
        llm: Any | None = None,
        settings: Settings | None = None,
        reranker: Any | None = None,
        agent_model: Any | None = None,
        cache: Any | None = None,
        rate_limiter: Any | None = None,
    ) -> TestClient:
        return TestClient(
            create_app(
                settings or make_settings(),
                store=store or FakeStore(),
                embedder=embedder,
                reranker=reranker or NullReranker(),
                llm=llm or ScriptedLLM(),
                agent_model=agent_model,
                cache=cache,
                rate_limiter=rate_limiter,
            )
        )

    return factory


def make_sqlite_bids_db(path: Path) -> None:
    """Create a small bids.db clone with the same schema as bid-radar."""
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            """
            CREATE TABLE bids (
                portal TEXT NOT NULL,
                bid_id TEXT NOT NULL,
                bid_number TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT '',
                closing_at TEXT,
                closing_text TEXT NOT NULL DEFAULT '',
                region TEXT NOT NULL DEFAULT '',
                url TEXT NOT NULL DEFAULT '',
                trade_bucket TEXT NOT NULL DEFAULT '',
                classification TEXT NOT NULL DEFAULT '',
                bid_type TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                categories TEXT NOT NULL DEFAULT '',
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                PRIMARY KEY (portal, bid_id)
            );
            """
        )
        connection.executemany(
            "INSERT INTO bids VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "Oakville",
                    "bid-001",
                    "RFQ-35-2026",
                    "Supply of De-icing Material",
                    "Open",
                    "2027-01-07T19:00:00Z",
                    "Thu Jan 7, 2027 2:00:00 PM (EST)",
                    "halton",
                    "https://example.gov.on.ca/oakville/rfq-35-2026",
                    "landscaping_snow",
                    "Goods",
                    "Request for Quotations",
                    "Supply and delivery of bags of ice melting product to three Town sites.",
                    "Aggregates Winter Salt",
                    "2026-12-13T19:27:45Z",
                    "2026-12-13T19:27:45Z",
                ),
                (
                    "Mississauga",
                    "bid-002",
                    "RFP-2026-221",
                    "City Centre Electrical Panel Upgrade",
                    "Open",
                    "2027-02-05T21:00:00Z",
                    "Fri Feb 5, 2027 4:00:00 PM (EST)",
                    "peel",
                    "https://example.gov.on.ca/mississauga/rfp-2026-221",
                    "electrical",
                    "Services",
                    "Request for Proposals",
                    "Replace six 600V distribution panels in the Civic Centre.",
                    "Electrical",
                    "2026-12-13T19:27:45Z",
                    "2026-12-13T19:27:45Z",
                ),
            ],
        )
        connection.commit()
    finally:
        connection.close()
