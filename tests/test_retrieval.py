"""Retrieval tests: SQL shape, RRF fusion, filters, reranking.

All of it runs against the in-memory FakeStore from conftest, so there is no
Postgres, no model download and no network.
"""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime

import pytest

from app.config import EMBEDDING_DIMS
from app.embeddings import EmbeddingError
from app.ingest import ingest_document
from app.retrieval import (
    RRF_K,
    Filters,
    HybridRetriever,
    build_or_tsquery,
    build_search_plan,
    build_where,
    rrf_fuse,
)


class OverlapReranker:
    """Deterministic cross encoder stand-in based on token overlap."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def rerank(self, query: str, documents):
        documents = list(documents)
        self.calls.append(len(documents))
        query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        scores = []
        for document in documents:
            document_tokens = set(re.findall(r"[a-z0-9]+", document.lower()))
            scores.append(len(query_tokens & document_tokens) / max(1, len(query_tokens)))
        return scores


class FailingReranker:
    def rerank(self, query: str, documents):
        raise RuntimeError("reranker model crashed")


def run(coroutine):
    return asyncio.run(coroutine)


def make_retriever(store, embedder, reranker=None, **kwargs) -> HybridRetriever:
    return HybridRetriever(
        store,
        embedder,
        reranker,
        rerank_enabled=kwargs.pop("rerank_enabled", reranker is not None),
        **kwargs,
    )


def test_where_clause_covers_every_filter():
    filters = Filters(
        region="halton",
        portal="Halton Region",
        trade_bucket="paving_sitework",
        source_type="tender_doc",
        open_only=True,
    )
    where = build_where(filters)
    assert "c.region = %s" in where.sql
    assert "c.portal = %s" in where.sql
    assert "c.trade_bucket = %s" in where.sql
    assert "d.source_type = %s" in where.sql
    assert "c.closing_at IS NOT NULL" in where.sql
    assert "c.closing_at > now()" in where.sql
    assert where.params == ("halton", "Halton Region", "paving_sitework", "tender_doc")


def test_no_filters_still_produces_a_valid_where_clause():
    where = build_where(None)
    assert where.sql == "WHERE TRUE"
    assert where.params == ()


def test_both_searches_use_the_identical_where_clause():
    filters = Filters(region="peel", source_type="bid_radar", open_only=True)
    where = build_where(filters)
    vector_plan = build_search_plan(
        "vector", query="panel upgrade", embedding=[0.01] * EMBEDDING_DIMS, filters=filters, limit=20
    )
    fts_plan = build_search_plan(
        "fts", query="panel upgrade", embedding=None, filters=filters, limit=20
    )
    assert where.sql in vector_plan.sql
    assert where.sql in fts_plan.sql
    span = len(where.params)
    assert vector_plan.params[1 : 1 + span] == fts_plan.params[1 : 1 + span] == where.params
    assert vector_plan.params[-1] == fts_plan.params[-1] == 20


def test_vector_sql_uses_cosine_similarity_and_hnsw_order():
    plan = build_search_plan(
        "vector", query="bond", embedding=[0.0] * EMBEDDING_DIMS, filters=Filters(), limit=7
    )
    assert "1 - (c.embedding <=> %s::vector)" in plan.sql
    assert "ORDER BY c.embedding <=> %s::vector" in plan.sql
    assert plan.sql.strip().endswith("LIMIT %s")
    assert plan.params[-1] == 7


def test_fts_sql_uses_ts_rank_cd_and_or_tsquery():
    plan = build_search_plan("fts", query="bid bond", embedding=None, filters=Filters(), limit=7)
    assert "ts_rank_cd(c.tsv, to_tsquery('english', %s))" in plan.sql
    assert "c.tsv @@ to_tsquery('english', %s)" in plan.sql
    assert plan.params[0] == "bid | bond"


def test_fts_sql_falls_back_to_plainto_tsquery_for_stopword_only_query():
    plan = build_search_plan(
        "fts", query="what is the of", embedding=None, filters=Filters(), limit=7
    )
    assert "plainto_tsquery('english', %s)" in plan.sql
    assert "(c.tsv, to_tsquery" not in plan.sql
    assert plan.params[0] == "what is the of"


def test_build_or_tsquery_keeps_meaningful_tokens():
    assert build_or_tsquery("What are the bid bond requirements?") == "bid | bond | requirements"
    assert build_or_tsquery("Halton Region watermain replacement") == (
        "halton | region | watermain | replacement"
    )
    assert build_or_tsquery("the of and to") == ""
    assert build_or_tsquery("") == ""


def test_build_or_tsquery_preserves_bid_numbers_and_deduplicates():
    assert build_or_tsquery("RFT-11-2026 addendum RFT-11-2026") == "rft-11-2026 | addendum"
    assert build_or_tsquery("contractor's obligations") == "contractor | obligations"


def test_filter_values_are_never_interpolated_into_sql():
    hostile = "halton' OR '1'='1"
    plan = build_search_plan(
        "vector",
        query="bond",
        embedding=[0.0] * EMBEDDING_DIMS,
        filters=Filters(region=hostile),
        limit=5,
    )
    assert hostile not in plan.sql
    assert hostile in plan.params


def test_search_plan_rejects_bad_input():
    with pytest.raises(ValueError):
        build_search_plan("vector", query="x", embedding=None, filters=None, limit=5)
    with pytest.raises(ValueError):
        build_search_plan("fts", query="   ", embedding=None, filters=None, limit=5)
    with pytest.raises(ValueError):
        build_search_plan("vector", query="x", embedding=[0.0], filters=None, limit=0)


def test_rrf_fusion_scores_and_ranks():
    vector_rows = [
        {"chunk_id": "a", "content": "alpha"},
        {"chunk_id": "b", "content": "beta"},
    ]
    fts_rows = [
        {"chunk_id": "b", "content": "beta"},
        {"chunk_id": "c", "content": "gamma"},
    ]
    fused = rrf_fuse(vector_rows, fts_rows, k=60)
    assert [chunk.chunk_id for chunk in fused] == ["b", "a", "c"]
    assert fused[0].rrf_score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[0].vector_rank == 2
    assert fused[0].fts_rank == 1
    assert fused[1].rrf_score == pytest.approx(1 / 61)
    assert fused[2].rrf_score == pytest.approx(1 / 62)
    assert fused[2].vector_rank is None
    assert fused[2].fts_rank == 2


def test_rrf_fusion_handles_empty_lists():
    assert rrf_fuse([], []) == []
    single = rrf_fuse([{"chunk_id": "a"}], [])
    assert [chunk.chunk_id for chunk in single] == ["a"]
    assert single[0].fts_rank is None


def test_retrieval_caps_results_at_top_k_final(corpus_store, embedder):
    retriever = make_retriever(corpus_store, embedder, OverlapReranker())
    outcome = run(
        retriever.retrieve(
            "contractor bond insurance electrical watermain",
            top_k_retrieve=20,
            top_k_final=2,
        )
    )
    assert len(outcome.chunks) == 2
    assert outcome.debug["candidate_counts"]["returned"] == 2


def test_hash_embedder_is_deterministic_and_normalized(embedder):
    vector = embedder.embed_query("bid bond percentage")
    assert len(vector) == EMBEDDING_DIMS
    assert vector == embedder.embed_query("bid bond percentage")
    assert vector != embedder.embed_query("electrical panel upgrade")
    assert sum(value * value for value in vector) == pytest.approx(1.0)


def test_corpus_ingested_once_per_document(corpus_store):
    assert len(corpus_store.documents) == 3
    assert len(corpus_store.chunks) >= 6
    assert {chunk["portal"] for chunk in corpus_store.chunks} == {"Halton Region", "Mississauga"}


def test_retrieval_returns_final_slice_with_debug(corpus_store, embedder):
    retriever = make_retriever(corpus_store, embedder, OverlapReranker())
    outcome = run(
        retriever.retrieve(
            "bid bond requirement for the Bronte Road watermain",
            filters=Filters(portal="Halton Region"),
            top_k_retrieve=20,
            top_k_final=5,
        )
    )
    assert 1 <= len(outcome.chunks) <= 5
    debug = outcome.debug
    assert debug["candidate_counts"]["vector"] > 0
    assert debug["candidate_counts"]["fts"] > 0
    assert debug["candidate_counts"]["returned"] == len(outcome.chunks)
    assert debug["rerank_enabled"] is True
    assert debug["latency_ms"] >= 0
    assert all(chunk.rerank_score is not None for chunk in outcome.chunks)
    scores = [chunk.rerank_score for chunk in outcome.chunks]
    assert scores == sorted(scores, reverse=True)


def test_natural_language_question_gets_fts_hits_and_fuses_both_ranks(corpus_store, embedder):
    retriever = make_retriever(corpus_store, embedder)
    query = "What are the bid bond and insurance requirements for the Halton watermain tender?"
    outcome = run(retriever.retrieve(query, top_k_retrieve=20, top_k_final=10, use_rerank=False))
    counts = outcome.debug["candidate_counts"]
    assert counts["fts"] > 0, "a multi-word natural question must match the full text index"
    assert counts["vector"] > 0
    assert outcome.debug["fts_query"] == (
        "bid | bond | insurance | requirements | halton | watermain | tender"
    )
    both = [chunk for chunk in outcome.chunks if chunk.vector_rank and chunk.fts_rank]
    assert both, "RRF should rank at least one chunk found by both halves"
    for chunk in outcome.chunks:
        expected = 0.0
        if chunk.vector_rank:
            expected += 1.0 / (RRF_K + chunk.vector_rank)
        if chunk.fts_rank:
            expected += 1.0 / (RRF_K + chunk.fts_rank)
        assert chunk.rrf_score == pytest.approx(expected)


def test_filters_restrict_candidates_before_ranking(corpus_store, embedder):
    retriever = make_retriever(corpus_store, embedder)
    outcome = run(
        retriever.retrieve(
            "panel upgrade electrical contractor",
            filters=Filters(portal="Mississauga"),
            top_k_retrieve=20,
            top_k_final=10,
            use_rerank=False,
        )
    )
    assert outcome.chunks
    assert {chunk.portal for chunk in outcome.chunks} == {"Mississauga"}


def test_source_type_filter_can_exclude_everything(corpus_store, embedder):
    retriever = make_retriever(corpus_store, embedder)
    outcome = run(
        retriever.retrieve("bid bond", filters=Filters(source_type="bid_radar"), top_k_final=5)
    )
    assert outcome.chunks == []
    assert outcome.debug["candidate_counts"] == {
        "vector": 0,
        "fts": 0,
        "fused": 0,
        "reranked": 0,
        "returned": 0,
    }


def test_open_only_excludes_past_closings(corpus_store, embedder):
    stale_id = corpus_store.chunks[0]["chunk_id"]
    corpus_store.chunks[0]["closing_at"] = datetime(2020, 1, 1, tzinfo=UTC)
    retriever = make_retriever(corpus_store, embedder)
    outcome = run(
        retriever.retrieve("bid bond", filters=Filters(open_only=True), top_k_final=20)
    )
    assert stale_id not in {chunk.chunk_id for chunk in outcome.chunks}
    assert outcome.chunks, "future tenders should still be returned"


def test_reranker_receives_only_the_top_candidates(corpus_store, embedder):
    reranker = OverlapReranker()
    retriever = make_retriever(corpus_store, embedder, reranker, rerank_depth=3)
    run(retriever.retrieve("bid bond", top_k_final=3))
    assert reranker.calls == [3]


def test_reranker_failure_falls_back_to_rrf_order(corpus_store, embedder):
    retriever = make_retriever(corpus_store, embedder, FailingReranker())
    outcome = run(retriever.retrieve("bid bond", top_k_final=4))
    assert outcome.debug["rerank_enabled"] is False
    assert outcome.chunks
    assert all(chunk.rerank_score is None for chunk in outcome.chunks)
    scores = [chunk.rrf_score for chunk in outcome.chunks]
    assert scores == sorted(scores, reverse=True)


def test_rerank_can_be_disabled_per_request(corpus_store, embedder):
    reranker = OverlapReranker()
    retriever = make_retriever(corpus_store, embedder, reranker)
    outcome = run(retriever.retrieve("bid bond", top_k_final=3, use_rerank=False))
    assert reranker.calls == []
    assert outcome.debug["rerank_enabled"] is False


def test_reranker_is_not_used_when_disabled_at_construction(corpus_store, embedder):
    reranker = OverlapReranker()
    retriever = make_retriever(corpus_store, embedder, reranker, rerank_enabled=False)
    outcome = run(retriever.retrieve("bid bond", top_k_final=3))
    assert reranker.calls == []
    assert outcome.debug["rerank_enabled"] is False


def test_conflicting_bid_bond_values_are_both_retrievable(corpus_store, embedder):
    """The 10 percent original and the 5 percent addendum must both surface."""
    retriever = make_retriever(corpus_store, embedder)
    outcome = run(
        retriever.retrieve(
            "bid bond percentage for Bronte Road watermain RFQ-26-118",
            filters=Filters(portal="Halton Region"),
            top_k_retrieve=20,
            top_k_final=20,
            use_rerank=False,
        )
    )
    text = " ".join(chunk.content for chunk in outcome.chunks)
    assert "ten percent (10%)" in text
    assert "five percent (5%)" in text


def test_addendum_wins_when_the_query_names_the_addendum(corpus_store, embedder):
    retriever = make_retriever(corpus_store, embedder, OverlapReranker())
    outcome = run(
        retriever.retrieve(
            "addendum 1 revised bid bond five percent RFQ-26-118",
            filters=Filters(portal="Halton Region"),
            top_k_retrieve=20,
            top_k_final=3,
        )
    )
    assert any("five percent (5%)" in chunk.content for chunk in outcome.chunks)


def test_empty_store_returns_no_chunks(store, embedder):
    retriever = make_retriever(store, embedder)
    outcome = run(retriever.retrieve("anything", top_k_final=5))
    assert outcome.chunks == []
    assert store.search_calls[0].filters == Filters()
    assert outcome.debug["candidate_counts"]["vector"] == 0


def test_retrieve_validates_arguments(corpus_store, embedder):
    retriever = make_retriever(corpus_store, embedder)
    with pytest.raises(ValueError):
        run(retriever.retrieve("   "))
    with pytest.raises(ValueError):
        run(retriever.retrieve("bond", top_k_retrieve=5, top_k_final=10))


def test_embedding_dimension_mismatch_is_caught_in_ingestion(store):
    class WrongEmbedder:
        dims = 3

        def embed_documents(self, texts):
            return [[0.1, 0.2, 0.3] for _ in texts]

        def embed_query(self, text: str):
            return [0.1, 0.2, 0.3]

    with pytest.raises(EmbeddingError):
        asyncio.run(
            ingest_document(
                external_key="wrong-dims",
                title="Wrong dimensions",
                text="A tender paragraph about a bid bond.",
                metadata={"portal": "Test"},
                store=store,
                embedder=WrongEmbedder(),
            )
        )
