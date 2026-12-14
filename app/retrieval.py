"""Hybrid retrieval: vector search plus full text search, fused with RRF.

Both searches share one WHERE clause built by ``build_where``. That is the point
of the design: a filter can never apply to only one half of the candidate set,
because a single function result is spliced into both statements.

Candidate lists are fused with Reciprocal Rank Fusion (k=60 by default), then
the top of the fused list is rescored by a cross encoder and cut to
``top_k_final``. Ranks and scores for every stage are returned so a failing
answer can be traced back to recall, fusion or reranking.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .embeddings import Embedder

logger = logging.getLogger(__name__)

RRF_K = 60
RERANK_DEPTH = 20

# Tokens keep internal hyphens so bid numbers such as RFT-11-2026 survive as one
# token. Leading and trailing hyphens are dropped because to_tsquery reads them
# as negation syntax.
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")

# Function words carry no retrieval signal and are removed before the query is
# handed to to_tsquery. Month names and domain nouns are deliberately absent so
# a query like "May 2027 closing" keeps "may". Anything with a digit is never a
# stopword, which is what keeps bid numbers intact.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by can cannot could did do does
    doing down during each few for from further had has have having he her here
    hers herself him himself his how i if in into is it its itself just me more
    most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their
    theirs them themselves then there these they this those through to too
    under until up very was we were what when where which while who whom why
    will with would you your yours yourself yourselves
    """.split()
)


def build_or_tsquery(query: str) -> str:
    """Turn a natural language question into an OR-ed tsquery expression.

    ``plainto_tsquery`` joins every word with AND, so a question with several
    words only matches a chunk that contains all of them. That is why a natural
    question used to return zero full text hits. This helper keeps the useful
    tokens and joins them with ``|`` instead, so a chunk that matches any term
    is a candidate and RRF can rank it.

    Returns an empty string when nothing survives, and the caller falls back to
    ``plainto_tsquery`` on the raw query.
    """
    seen: set[str] = set()
    tokens: list[str] = []
    for match in _TOKEN_PATTERN.finditer(query or ""):
        token = match.group(0).lower()
        if len(token) == 1 and token.isalpha():
            continue
        if token in STOPWORDS or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return " | ".join(tokens)

_VECTOR_SQL_TEMPLATE = """
SELECT
    c.id::text AS chunk_id,
    c.document_id::text AS document_id,
    d.bid_number,
    d.title,
    d.portal,
    d.source_type,
    c.section_label,
    c.content,
    c.region,
    c.trade_bucket,
    c.closing_at,
    c.chunk_index,
    1 - (c.embedding <=> %s::vector) AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id
{where}
ORDER BY c.embedding <=> %s::vector
LIMIT %s
"""

_FTS_SQL_TEMPLATE = """
SELECT
    c.id::text AS chunk_id,
    c.document_id::text AS document_id,
    d.bid_number,
    d.title,
    d.portal,
    d.source_type,
    c.section_label,
    c.content,
    c.region,
    c.trade_bucket,
    c.closing_at,
    c.chunk_index,
    ts_rank_cd(c.tsv, {tsquery}) AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id
{where} AND c.tsv @@ {tsquery}
ORDER BY score DESC, c.id
LIMIT %s
"""


@dataclass(frozen=True)
class Filters:
    """Metadata filters applied inside SQL before either index is consulted."""

    region: str | None = None
    portal: str | None = None
    trade_bucket: str | None = None
    source_type: Literal["bid_radar", "tender_doc"] | None = None
    open_only: bool = False


@dataclass(frozen=True)
class WhereClause:
    sql: str
    params: tuple[Any, ...]


@dataclass(frozen=True)
class SearchPlan:
    """One executable search statement plus the filters it was built from."""

    kind: Literal["vector", "fts"]
    sql: str
    params: tuple[Any, ...]
    filters: Filters
    limit: int


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    content: str
    section_label: str = ""
    bid_number: str = ""
    title: str = ""
    portal: str = ""
    source_type: str = ""
    region: str = ""
    trade_bucket: str = ""
    closing_at: Any = None
    chunk_index: int = 0
    vector_rank: int | None = None
    fts_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


@dataclass
class RetrievalOutcome:
    chunks: list[RetrievedChunk]
    debug: dict[str, Any] = field(default_factory=dict)


def build_where(filters: Filters | None, *, chunk_alias: str = "c") -> WhereClause:
    """Build the shared filter clause.

    ``source_type`` lives on documents, so it is qualified with the document
    alias ``d``. Every other filter is denormalized onto chunks and stays in the
    chunk table.
    """
    clauses: list[str] = ["TRUE"]
    params: list[Any] = []
    if filters is not None:
        if filters.region:
            clauses.append(f"{chunk_alias}.region = %s")
            params.append(filters.region)
        if filters.portal:
            clauses.append(f"{chunk_alias}.portal = %s")
            params.append(filters.portal)
        if filters.trade_bucket:
            clauses.append(f"{chunk_alias}.trade_bucket = %s")
            params.append(filters.trade_bucket)
        if filters.source_type:
            clauses.append("d.source_type = %s")
            params.append(filters.source_type)
        if filters.open_only:
            clauses.append(f"{chunk_alias}.closing_at IS NOT NULL")
            clauses.append(f"{chunk_alias}.closing_at > now()")
    where = "WHERE " + " AND ".join(clauses)
    return WhereClause(sql=where, params=tuple(params))


def build_search_plan(
    kind: Literal["vector", "fts"],
    *,
    query: str,
    embedding: Sequence[float] | None,
    filters: Filters | None,
    limit: int,
) -> SearchPlan:
    """Build an executable statement for one search half."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    where = build_where(filters)
    if kind == "vector":
        if embedding is None:
            raise ValueError("vector search needs an embedding")
        from .db import to_pgvector

        vector = to_pgvector(embedding)
        sql = _VECTOR_SQL_TEMPLATE.format(where=where.sql)
        params = (vector, *where.params, vector, limit)
    else:
        if not query or not query.strip():
            raise ValueError("text search needs a non empty query")
        sanitized = build_or_tsquery(query)
        if sanitized:
            tsquery = "to_tsquery('english', %s)"
            tsquery_param = sanitized
        else:
            # A query made only of stopwords would produce an empty tsquery, so
            # the raw text goes through plainto_tsquery, which tolerates it.
            tsquery = "plainto_tsquery('english', %s)"
            tsquery_param = query
        sql = _FTS_SQL_TEMPLATE.format(where=where.sql, tsquery=tsquery)
        params = (tsquery_param, *where.params, tsquery_param, limit)
    return SearchPlan(kind=kind, sql=sql, params=params, filters=filters or Filters(), limit=limit)


def rrf_fuse(
    vector_rows: Sequence[dict[str, Any]],
    fts_rows: Sequence[dict[str, Any]],
    *,
    k: int = RRF_K,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion over two ranked candidate lists.

    Score is sum(1 / (k + rank)) with rank starting at 1. A chunk that appears
    in both lists accumulates both terms, which is what makes agreement between
    the two retrievers count more than a single confident hit.
    """
    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    def add(rows: Sequence[dict[str, Any]], kind: Literal["vector", "fts"]) -> None:
        for rank, row in enumerate(rows, start=1):
            chunk_id = str(row.get("chunk_id") or row.get("id") or "")
            if not chunk_id:
                continue
            chunk = fused.get(chunk_id)
            if chunk is None:
                chunk = RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=str(row.get("document_id", "")),
                    content=str(row.get("content", "")),
                    section_label=str(row.get("section_label") or ""),
                    bid_number=str(row.get("bid_number") or ""),
                    title=str(row.get("title") or ""),
                    portal=str(row.get("portal") or ""),
                    source_type=str(row.get("source_type") or ""),
                    region=str(row.get("region") or ""),
                    trade_bucket=str(row.get("trade_bucket") or ""),
                    closing_at=row.get("closing_at"),
                    chunk_index=int(row.get("chunk_index") or 0),
                )
                fused[chunk_id] = chunk
            if kind == "vector":
                chunk.vector_rank = rank
            else:
                chunk.fts_rank = rank
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    add(vector_rows, "vector")
    add(fts_rows, "fts")
    ordered = sorted(fused.values(), key=lambda chunk: (-scores[chunk.chunk_id], chunk.chunk_id))
    for chunk in ordered:
        chunk.rrf_score = scores[chunk.chunk_id]
    return ordered


class HybridRetriever:
    """Vector plus full text retrieval with optional cross encoder reranking."""

    def __init__(
        self,
        store: Any,
        embedder: Embedder,
        reranker: Any | None = None,
        *,
        rrf_k: int = RRF_K,
        rerank_depth: int = RERANK_DEPTH,
        rerank_enabled: bool = True,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._rrf_k = rrf_k
        self._rerank_depth = rerank_depth
        self._rerank_enabled = rerank_enabled

    async def retrieve(
        self,
        query: str,
        *,
        filters: Filters | None = None,
        top_k_retrieve: int = 20,
        top_k_final: int = 5,
        use_rerank: bool = True,
    ) -> RetrievalOutcome:
        query = (query or "").strip()
        if not query:
            raise ValueError("query must not be empty")
        if top_k_final > top_k_retrieve:
            raise ValueError("top_k_final must not exceed top_k_retrieve")
        started = time.perf_counter()

        embedding = await asyncio.to_thread(self._embedder.embed_query, query)
        vector_plan = build_search_plan(
            "vector", query=query, embedding=embedding, filters=filters, limit=top_k_retrieve
        )
        fts_plan = build_search_plan(
            "fts", query=query, embedding=None, filters=filters, limit=top_k_retrieve
        )
        vector_rows, fts_rows = await asyncio.gather(
            self._store.search(vector_plan),
            self._store.search(fts_plan),
        )

        fused = rrf_fuse(vector_rows, fts_rows, k=self._rrf_k)
        rerank_candidates = fused[: self._rerank_depth]

        rerank_scores: list[float] | None = None
        rerank_used = bool(use_rerank and self._rerank_enabled and self._reranker is not None)
        if rerank_used and rerank_candidates:
            try:
                rerank_scores = await asyncio.to_thread(
                    self._reranker.rerank,
                    query,
                    [chunk.content for chunk in rerank_candidates],
                )
            except Exception as exc:  # a reranker outage must not lose retrieval
                logger.warning("reranker failed, falling back to RRF order: %s", exc)
                rerank_scores = None

        if rerank_scores:
            expected = len(rerank_candidates)
            if len(rerank_scores) != expected:
                logger.warning(
                    "reranker returned %s scores for %s candidates, falling back to RRF order",
                    len(rerank_scores),
                    expected,
                )
                rerank_scores = None
            else:
                for chunk, score in zip(rerank_candidates, rerank_scores, strict=True):
                    chunk.rerank_score = float(score)
                rerank_candidates.sort(
                    key=lambda chunk: (-(chunk.rerank_score or 0.0), -chunk.rrf_score)
                )
        else:
            rerank_used = False

        result = rerank_candidates[:top_k_final] if rerank_used else fused[:top_k_final]
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        debug = {
            "query": query,
            "candidate_counts": {
                "vector": len(vector_rows),
                "fts": len(fts_rows),
                "fused": len(fused),
                "reranked": len(rerank_candidates) if rerank_used else 0,
                "returned": len(result),
            },
            "rrf_k": self._rrf_k,
            "rerank_enabled": rerank_used,
            "fts_query": build_or_tsquery(query),
            "latency_ms": latency_ms,
        }
        return RetrievalOutcome(chunks=list(result), debug=debug)
