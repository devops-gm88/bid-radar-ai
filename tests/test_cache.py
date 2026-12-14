"""Response cache tests: key determinism, hits, invalidation and fail-open."""

from __future__ import annotations

import asyncio
import json

from app.cache import (
    InMemoryCache,
    build_cache_key,
    canonical_filters,
    normalize_query,
)
from conftest import ScriptedLLM, load_fixture, make_settings

QUERY = {"query": "What bid bond does RFQ-26-118 require?"}


def key(**overrides):
    values = {
        "corpus_version": 1,
        "prompt_version": "v1.0",
        "model": "fake-chat-v1",
        "query": QUERY["query"],
        "filters": {"region": "halton", "open_only": False},
        "top_k_retrieve": 20,
        "top_k_final": 5,
        "use_rerank": False,
    }
    values.update(overrides)
    return build_cache_key(**values)


def test_cache_key_is_stable_and_commits_to_every_input():
    base = key()
    assert base == key()
    assert base.startswith("bidradar:query:")
    assert len(base.split(":")[-1]) == 64
    changed = [
        key(corpus_version=2),
        key(prompt_version="v1.1"),
        key(model="other-model"),
        key(query="a different question"),
        key(filters={"region": "peel", "open_only": False}),
        key(top_k_retrieve=10),
        key(top_k_final=3),
        key(use_rerank=True),
    ]
    assert len(set(changed)) == len(changed)
    assert base not in changed


def test_cache_key_ignores_whitespace_and_case():
    # Hash the same value under different spellings.
    assert key(query="Watermain   REPLACEMENT") == key(query="watermain replacement")
    assert normalize_query("  Watermain\tReplacement \n") == "watermain replacement"


def test_cache_key_ignores_filter_order_and_unset_filters():
    ordered = {"region": "halton", "portal": None, "trade_bucket": None}
    assert canonical_filters(ordered) == {"region": "halton"}
    assert key(filters=ordered) == key(filters={"region": "halton"})


def test_memory_cache_version_bumps_invalidate_the_key():
    cache = InMemoryCache()

    async def run() -> None:
        await cache.set(key(corpus_version=0), "payload")
        assert await cache.get(key(corpus_version=0)) == "payload"
        bumped = await cache.bump_corpus_version()
        assert bumped == 1
        assert await cache.corpus_version() == 1
        assert await cache.get(key(corpus_version=bumped)) is None

    asyncio.run(run())


def test_query_hits_the_cache_and_spends_no_tokens(client_factory, corpus_store):
    llm = ScriptedLLM()
    client = client_factory(store=corpus_store, llm=llm)

    first = client.post("/v1/query", json=QUERY)
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["retrieval_debug"]["cache_hit"] is False
    assert body["usage"]["prompt_tokens"] > 0
    calls_after_first = len(llm.calls)

    second = client.post("/v1/query", json=QUERY)
    assert second.status_code == 200, second.text
    cached = second.json()
    assert cached["retrieval_debug"]["cache_hit"] is True
    assert cached["usage"]["prompt_tokens"] == 0
    assert cached["usage"]["completion_tokens"] == 0
    assert cached["answer"] == body["answer"]
    assert cached["citations"] == body["citations"]
    assert len(llm.calls) == calls_after_first


def test_different_filters_miss_the_cache(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    first = client.post("/v1/query", json={**QUERY, "filters": {"region": "halton"}})
    assert first.status_code == 200
    second = client.post("/v1/query", json={**QUERY, "filters": {"region": "peel"}})
    assert second.status_code == 200
    assert second.json()["retrieval_debug"]["cache_hit"] is False


def test_ingest_invalidates_the_cache(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    assert client.post("/v1/query", json=QUERY).json()["retrieval_debug"]["cache_hit"] is False
    assert client.post("/v1/query", json=QUERY).json()["retrieval_debug"]["cache_hit"] is True

    ingested = client.post(
        "/v1/ingest/document",
        json={
            "external_key": "hamilton-rfq-2026-900",
            "title": "RFQ 2026-900 Road Resurfacing",
            "text": load_fixture("mississauga_rfp_2026_221_electrical.md"),
            "metadata": {"region": "hamilton", "portal": "Hamilton"},
        },
    )
    assert ingested.status_code == 200, ingested.text
    assert ingested.json()["skipped"] is False

    after = client.post("/v1/query", json=QUERY)
    assert after.status_code == 200
    assert after.json()["retrieval_debug"]["cache_hit"] is False


def test_a_skipped_ingest_does_not_bump_the_version(client_factory):
    client = client_factory()
    payload = {
        "external_key": "halton-rfq-26-118",
        "title": "RFQ-26-118 Watermain Replacement on Bronte Road",
        "text": load_fixture("halton_rfq_26_118_watermain.md"),
        "metadata": {"region": "halton", "bid_number": "RFQ-26-118"},
    }
    assert client.post("/v1/ingest/document", json=payload).json()["skipped"] is False
    assert client.post("/v1/query", json=QUERY).json()["retrieval_debug"]["cache_hit"] is False
    assert client.post("/v1/query", json=QUERY).json()["retrieval_debug"]["cache_hit"] is True

    skipped = client.post("/v1/ingest/document", json=payload)
    assert skipped.json()["skipped"] is True
    assert client.post("/v1/query", json=QUERY).json()["retrieval_debug"]["cache_hit"] is True


def test_traces_record_cache_hits(client_factory, corpus_store, tmp_path):
    trace_path = tmp_path / "traces.jsonl"
    client = client_factory(
        store=corpus_store,
        settings=make_settings(trace_log_path=trace_path),
    )
    client.post("/v1/query", json=QUERY)
    client.post("/v1/query", json=QUERY)
    records = [json.loads(line) for line in trace_path.read_text().splitlines() if line]
    assert [record["cache_hit"] for record in records] == [False, True]
    assert records[1]["prompt_tokens"] == 0
    assert records[1]["estimated_cost_usd"] == 0.0


def test_a_broken_cache_never_fails_a_request(client_factory, corpus_store):
    class BrokenCache:
        async def get(self, key):
            raise RuntimeError("cache read exploded")

        async def set(self, key, value, ttl_s=3600):
            raise RuntimeError("cache write exploded")

        async def corpus_version(self):
            raise RuntimeError("cache version exploded")

        async def bump_corpus_version(self):
            raise RuntimeError("cache bump exploded")

        async def health(self):
            raise RuntimeError("cache health exploded")

        async def close(self):
            return None

    client = client_factory(store=corpus_store, cache=BrokenCache())
    response = client.post("/v1/query", json=QUERY)
    assert response.status_code == 200, response.text
    assert response.json()["retrieval_debug"]["cache_hit"] is False
    assert client.get("/health").json()["redis"] == "unavailable"
