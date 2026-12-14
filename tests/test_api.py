"""API tests. Offline: in-memory store, scripted chat model, temp SQLite copy.

The API is exercised through fastapi.testclient, which runs the real routing,
validation, response models and SSE framing. Nothing leaves the process.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from app.llm import LLMOutputError, is_retryable, parse_answer_payload
from app.schemas import QueryResponse


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for frame in body.strip().split("\n\n"):
        if not frame.strip():
            continue
        event = "message"
        data = None
        for line in frame.splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        events.append((event, data))
    return events


def make_bids_sqlite(path: Path) -> None:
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
                    "Fri Feb 5, 2027 4:00 PM (EST)",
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


def test_health_reports_postgres_and_pgvector(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["postgres"] == "ok"
    assert body["pgvector"].startswith("pgvector ")


def test_health_degrades_when_postgres_is_down(client_factory):
    from app.db import StoreUnavailable

    class DownStore:
        async def health(self):
            raise StoreUnavailable("cannot connect to Postgres: connection refused")

        async def close(self):
            return None

    client = client_factory(store=DownStore())
    response = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["postgres"] == "unavailable"
    assert "connection refused" in body["detail"]


def test_health_degrades_when_pgvector_is_missing(client_factory):
    from conftest import FakeStore

    client = client_factory(store=FakeStore(pgvector_missing=True))
    response = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["pgvector"] == "missing"
    assert "pgvector" in body["detail"]


def test_query_returns_grounded_answer_with_citations(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    response = client.post(
        "/v1/query",
        json={"query": "What bid bond percentage does the Bronte Road watermain RFQ require?"},
    )
    assert response.status_code == 200
    body = QueryResponse.model_validate(response.json())
    assert body.status == "answered"
    assert body.answer
    assert body.citations
    citation = body.citations[0]
    assert citation.chunk_id
    assert citation.quote
    stored = next(chunk for chunk in corpus_store.chunks if chunk["chunk_id"] == citation.chunk_id)
    assert citation.quote.lower() in stored["content"].lower()
    assert body.retrieval_debug.candidate_counts.vector > 0
    assert body.retrieval_debug.candidate_counts.fts > 0
    assert body.usage.prompt_tokens == 321
    assert body.usage.model == "fake-chat-v1"


def test_query_applies_metadata_filters(client_factory, corpus_store, embedder):
    client = client_factory(store=corpus_store)
    response = client.post(
        "/v1/query",
        json={
            "query": "What is the bid bond and shutdown window?",
            "filters": {"portal": "Mississauga"},
        },
    )
    assert response.status_code == 200
    body = QueryResponse.model_validate(response.json())
    assert body.citations
    mississauga_id = corpus_store.documents["mississauga-rfp-2026-221"]["id"]
    assert {citation.document_id for citation in body.citations} == {mississauga_id}


def test_query_cites_the_addendum_that_revises_the_bid_bond(client_factory, corpus_store):
    from conftest import ScriptedLLM

    addendum_chunk = next(
        chunk for chunk in corpus_store.chunks if "five percent (5%)" in chunk["content"]
    )
    quote = (
        "The bid bond requirement is reduced from ten percent (10%) to five percent (5%) "
        "of the total bid price."
    )
    llm = ScriptedLLM(
        payload={
            "status": "answered",
            "answer": "Addendum No. 1 reduces the bid bond to five percent (5%) of the bid price.",
            "citations": [{"chunk_id": addendum_chunk["chunk_id"], "quote": quote}],
        }
    )
    client = client_factory(store=corpus_store, llm=llm)
    response = client.post(
        "/v1/query",
        json={
            "query": "What bid bond does RFQ-26-118 require after the addendum?",
            "filters": {"portal": "Halton Region"},
        },
    )
    assert response.status_code == 200
    body = QueryResponse.model_validate(response.json())
    assert body.status == "answered"
    assert len(body.citations) == 1
    citation = body.citations[0]
    assert citation.section_label.startswith("Revision 1")
    assert citation.document_id == addendum_chunk["document_id"]
    assert "five percent (5%)" in body.answer


def test_query_returns_insufficient_evidence_when_the_model_says_so(client_factory, corpus_store):
    from conftest import ScriptedLLM

    llm = ScriptedLLM(
        payload={
            "status": "insufficient_evidence",
            "answer": "The retrieved tender text does not state a paving completion date.",
            "citations": [],
        }
    )
    client = client_factory(store=corpus_store, llm=llm)
    response = client.post("/v1/query", json={"query": "When is paving finished?"})
    assert response.status_code == 200
    body = QueryResponse.model_validate(response.json())
    assert body.status == "insufficient_evidence"
    assert body.citations == []
    assert body.answer


def test_query_drops_citations_outside_the_retrieved_set(client_factory, corpus_store):
    from conftest import ScriptedLLM

    llm = ScriptedLLM(
        payload={
            "status": "answered",
            "answer": "The addendum reduces the bond.",
            "citations": [{"chunk_id": "ghost-chunk", "quote": "five percent (5%)"}],
        }
    )
    client = client_factory(store=corpus_store, llm=llm)
    response = client.post("/v1/query", json={"query": "bid bond"})
    assert response.status_code == 200
    body = QueryResponse.model_validate(response.json())
    assert body.status == "answered"
    assert body.citations == []


def test_query_drops_citations_with_an_ungrounded_quote(client_factory, corpus_store):
    from conftest import ScriptedLLM

    real_chunk = corpus_store.chunks[0]["chunk_id"]
    llm = ScriptedLLM(
        payload={
            "status": "answered",
            "answer": "The bond is fifty percent.",
            "citations": [{"chunk_id": real_chunk, "quote": "The bid bond is fifty percent."}],
        }
    )
    client = client_factory(store=corpus_store, llm=llm)
    response = client.post("/v1/query", json={"query": "bid bond"})
    assert response.status_code == 200
    assert response.json()["citations"] == []


def test_query_skips_the_model_when_nothing_was_retrieved(client_factory, store):
    from conftest import ScriptedLLM

    llm = ScriptedLLM()
    client = client_factory(store=store, llm=llm)
    response = client.post("/v1/query", json={"query": "bid bond"})
    assert response.status_code == 200
    body = QueryResponse.model_validate(response.json())
    assert body.status == "insufficient_evidence"
    assert body.citations == []
    assert llm.calls == []


def test_query_rejects_blank_query(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    response = client.post("/v1/query", json={"query": "   "})
    assert response.status_code == 422


def test_query_rejects_top_k_final_above_top_k_retrieve(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    response = client.post(
        "/v1/query", json={"query": "bid bond", "top_k_retrieve": 5, "top_k_final": 10}
    )
    assert response.status_code == 422


def test_query_maps_model_failures_to_bad_gateway(client_factory, corpus_store):
    from conftest import ScriptedLLM

    client = client_factory(store=corpus_store, llm=ScriptedLLM(fail=True))
    response = client.post("/v1/query", json={"query": "bid bond"})
    assert response.status_code == 502
    assert "chat completion failed" in response.json()["detail"]


def test_stream_emits_retrieval_tokens_and_done(client_factory, corpus_store):
    from conftest import ScriptedLLM

    llm = ScriptedLLM(tokens=["The bid bond is ", "five percent (5%) ", "per Addendum 1."])
    client = client_factory(store=corpus_store, llm=llm)
    response = client.post("/v1/query/stream", json={"query": "What is the bid bond?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "retrieval"
    assert names[-1] == "done"
    assert names.count("token") == 3
    retrieval = events[0][1]
    assert retrieval["chunks"]
    assert retrieval["chunks"][0]["chunk_id"]
    tokens = "".join(data["token"] for name, data in events if name == "token")
    done = events[-1][1]
    assert done["status"] == "answered"
    assert done["answer"] == tokens
    assert done["usage"]["prompt_tokens"] == 210
    assert done["retrieval_debug"]["rerank_enabled"] is False


def test_stream_without_candidates_reports_insufficient_evidence(client_factory, store):
    from conftest import ScriptedLLM

    llm = ScriptedLLM()
    client = client_factory(store=store, llm=llm)
    response = client.post("/v1/query/stream", json={"query": "bid bond"})
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert events[0][0] == "retrieval"
    assert events[0][1]["chunks"] == []
    assert events[1][0] == "done"
    assert events[1][1]["status"] == "insufficient_evidence"
    assert llm.calls == []


def test_ingest_is_idempotent(client_factory, store):
    client = client_factory(store=store)
    payload = {
        "external_key": "oakville:spec-1",
        "title": "RFQ-35-2026 Supply of De-icing Material",
        "text": (
            "## Scope\nSupply and deliver 4,000 bags of ice melting product to three "
            "Town of Oakville sites.\n\n## Bid security\nA bid bond of 10% is required."
        ),
        "metadata": {"portal": "Oakville", "region": "halton", "trade_bucket": "landscaping_snow"},
    }
    first = client.post("/v1/ingest/document", json=payload)
    assert first.status_code == 200
    first_body = first.json()
    assert first_body["skipped"] is False
    assert first_body["chunks"] >= 1

    second = client.post("/v1/ingest/document", json=payload)
    assert second.status_code == 200
    second_body = second.json()
    assert second_body["skipped"] is True
    assert second_body["chunks"] == 0
    assert second_body["content_sha256"] == first_body["content_sha256"]
    assert len(store.documents) == 1


def test_ingest_rejects_an_empty_document(client_factory, store):
    client = client_factory(store=store)
    response = client.post(
        "/v1/ingest/document", json={"external_key": "x", "title": "x", "text": ""}
    )
    assert response.status_code == 422


def test_sync_ingests_bids_without_touching_the_sqlite_file(client_factory, store, tmp_path):
    sqlite_path = tmp_path / "bids.db"
    make_bids_sqlite(sqlite_path)
    digest_before = hashlib.sha256(sqlite_path.read_bytes()).hexdigest()
    mtime_before = sqlite_path.stat().st_mtime_ns

    client = client_factory(store=store)
    response = client.post("/v1/sync/bids", json={"sqlite_path": str(sqlite_path)})
    assert response.status_code == 200
    body = response.json()
    assert body["scanned"] == 2
    assert body["inserted"] == 2
    assert body["updated"] == 0
    assert body["chunks_written"] > 0
    assert len(store.documents) == 2
    assert {document["record"].source_type for document in store.documents.values()} == {
        "bid_radar"
    }

    assert hashlib.sha256(sqlite_path.read_bytes()).hexdigest() == digest_before
    assert sqlite_path.stat().st_mtime_ns == mtime_before

    again = client.post("/v1/sync/bids", json={"sqlite_path": str(sqlite_path)})
    assert again.status_code == 200
    second = again.json()
    assert second["inserted"] == 0
    assert second["updated"] == 0
    assert second["unchanged"] == 2
    assert second["chunks_written"] == 0


def test_sync_reports_a_missing_file(client_factory, store, tmp_path):
    client = client_factory(store=store)
    response = client.post(
        "/v1/sync/bids", json={"sqlite_path": str(tmp_path / "missing.db")}
    )
    assert response.status_code == 400
    assert "not found" in response.json()["detail"]


def test_retry_predicate_targets_rate_limits_and_server_errors():
    class Boom(Exception):
        def __init__(self, status_code):
            super().__init__(f"http {status_code}")
            self.status_code = status_code

    assert is_retryable(Boom(429))
    assert is_retryable(Boom(500))
    assert is_retryable(Boom(503))
    assert not is_retryable(Boom(400))
    assert not is_retryable(ValueError("bad request"))

    RateLimitError = type("RateLimitError", (Exception,), {})
    assert is_retryable(RateLimitError("slow down"))


def test_model_reply_parser_accepts_fenced_json_and_rejects_junk():
    payload = parse_answer_payload(
        '```json\n{"status": "answered", "answer": "5%", "citations": []}\n```'
    )
    assert payload.status == "answered"
    assert payload.answer == "5%"

    with pytest.raises(LLMOutputError):
        parse_answer_payload("the model rambled instead of returning JSON")


def test_streaming_endpoint_requires_a_valid_body(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    response = client.post("/v1/query/stream", json={"query": ""})
    assert response.status_code == 422
