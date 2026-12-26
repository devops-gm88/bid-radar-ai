# Bid Radar AI

Production hybrid retrieval and structured extraction API over Ontario
municipal tenders. It reads the existing Bid Radar SQLite store, embeds every bid
and tender document into Postgres with pgvector, retrieves with vector plus full
text search fused by Reciprocal Rank Fusion, reranks the fused list with a cross
encoder, and answers through an OpenAI compatible chat model with validated
citations.

Milestone 4 adds the operational layer: a psycopg async connection pool, a Redis
response cache keyed on the corpus and prompt versions, optional scoped API key
authentication, per-tenant sliding window rate limiting, a full stack Docker
Compose file with a production gunicorn command, and CI that runs the offline
suite plus a public safety gate.

The API is deliberately plain FastAPI plus psycopg. No orchestration framework,
no vector database service, no hidden global state. Tests run offline.

## Architecture

```
                    +-----------------------------+
   /v1/* requests    |  FastAPI, gunicorn workers  |
  ---------------->  |  api key, rate limit        |
                    +--------------+--------------+
                                   |
                 +-----------------+------------------+
                 |                                    |
        +--------v---------+                 +--------v---------+
        | Redis            |                 | Postgres         |
        | answers          |                 | pgvector         |
        | corpus version   |                 | documents        |
        | rate windows     |                 | chunks           |
        +------------------+                 +------------------+
```

One `POST /v1/query` goes through these steps:

1. `app.security` verifies the optional API key, then the sliding window limit.
2. `app.cache` builds a SHA-256 key from `corpus_version`, `PROMPT_VERSION`,
   `LLM_MODEL`, the normalized query, the sorted filters, `top_k_retrieve`,
   `top_k_final` and `use_rerank`. A hit returns the stored answer with
   `cache_hit: true` and zero tokens.
3. On a miss, `app.retrieval` runs the vector and full text statements in
   parallel over the pool in `app.db`, fuses with RRF, reranks, and `app.llm`
   answers with validated citations.
4. The answer is stored under the same key. The next ingestion or sync bumps
   `corpus_version`, so the old key can never be read again.

Redis is optional and both users fail open. A cache outage becomes a miss and a
rate limiter outage falls back to a process local window, so the API keeps
serving.

## Capabilities

- Schema for `documents` and `chunks` with pgvector, HNSW and GIN indexes
- Recursive paragraph and sentence chunker that keeps section labels
- Local fastembed embedder (`BAAI/bge-small-en-v1.5`, 384 dims) behind an `Embedder` protocol
- Optional OpenAI compatible embeddings endpoint selected by `EMBEDDING_PROVIDER`
- Read only sync from `bid-radar/data/bids.db` with sha based change detection
- Idempotent single document ingestion
- Hybrid retrieval with shared SQL filters, RRF fusion and cross encoder reranking
- Grounded answering with JSON mode, citation validation and `insufficient_evidence`
- Server Sent Events streaming endpoint
- Offline pytest suite with synthetic Ontario tender fixtures
- Fixed OR tsquery, bounded qualification agent and read only MCP endpoint (milestone 2)
- Prompt versioning, JSONL tracing with cost estimation and golden dataset runner (milestone 3)
- Async connection pool, Redis response cache, scoped tenant auth, per-tenant rate limiting, compose stack and CI (milestone 4)

## Layout

```
app/
  config.py       environment settings, validation, redacted DSN
  chunker.py      paragraph and sentence chunker with section labels
  embeddings.py   Embedder protocol, fastembed, OpenAI compatible, test embedder
  db.py           psycopg connection pool store, upsert statements, health check
  cache.py        CacheBackend, Redis and in-memory response cache, key builder
  security.py     scoped credential checks and per-tenant sliding window limiter
  ingest.py       bids.db sync, renderer, document ingestion
  retrieval.py    filter clause, OR tsquery builder, vector and FTS plans, RRF
  reranker.py     cross encoder reranker and null fallback
  llm.py          chat client with tenacity retries, tool calling, grounded answering
  tools.py        agent tool definitions, JSON execution, fit check
  agent.py        bounded tool calling qualification loop and grounding guards
  mcp.py          read only MCP tools over JSON-RPC 2.0
  schemas.py      Pydantic request and response models
  main.py         app factory, endpoints, SSE framing, cache wiring
db/001_init.sql   schema, indexes, updated_at trigger
Dockerfile        multi-stage image, non-root user, healthcheck, gunicorn
docker-compose.yml  db, redis and api services
scripts/check_public_safe.sh  tracked secret and private path gate
.github/workflows/ci.yml      lint, offline tests, public safety gate
evals/            golden benchmark and pre-IRAP baseline failure logger
tests/            offline tests and fixtures
```

## Quick start

### Full stack with Docker

```bash
cp .env.example .env
# set POSTGRES_PASSWORD and, if the API should require a key, API_AUTH_KEY
docker compose up -d --build
curl -s http://127.0.0.1:8080/health
```

`api` waits for healthy `db` and `redis`, then gunicorn starts
`WEB_CONCURRENCY` uvicorn workers. The response cache lives in the `cache`
volume. `BIDS_DATA_DIR` can point at an absolute host directory, which is
mounted read only at `/data`, so `/v1/sync/bids` can read the real
`bids.db`.

### Local Python run

```bash
cp .env.example .env
# edit .env: set POSTGRES_PASSWORD, DATABASE_URL, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
docker compose up -d
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8080
```

The Postgres image applies `db/001_init.sql` on first startup only. To rebuild
the database from scratch, remove the volume:

```bash
docker compose down -v
docker compose up -d
```

Runtime dependencies of note: Postgres 17 with pgvector, `psycopg[binary]`,
`fastembed`, `openai`. The first fastembed call downloads model weights.

## Configuration

All values are read from the environment, and from `.env` next to this README
when present. `.env.example` is the template; it contains placeholders only.

- ``DATABASE_URL``: default local compose DSN. Full psycopg DSN
- ``BIDS_DB_PATH``: default `~/Workspace/bid-radar/data/bids.db`. Opened read only
- ``EMBEDDING_PROVIDER``: default `fastembed`. `fastembed`, `openai`, or `deterministic`
- ``EMBEDDING_MODEL``: default `BAAI/bge-small-en-v1.5`. Must produce 384 dimensions
- ``EMBEDDING_DIMS``: default `384`. Fixed by the schema
- ``EMBEDDING_API_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_API_MODEL``: default empty. Used when provider is `openai`
- ``LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL``: default empty. Any OpenAI compatible endpoint
- ``LLM_TIMEOUT_SECONDS`, `LLM_MAX_ATTEMPTS``: default `60`, `3`. Retry budget for 429, timeout, 5xx
- ``LLM_JSON_MODE``: default `true`. Set `false` if the gateway rejects `response_format`
- ``RERANK_ENABLED``: default `true`. Set `false` for RRF only
- ``RERANK_MODEL``: default `Xenova/ms-marco-MiniLM-L-6-v2`. `BAAI/bge-reranker-base` also works
- ``TOP_K_RETRIEVE`, `TOP_K_FINAL`, `RRF_K``: default `20`, `5`, `60`. Retrieval defaults
- ``CHUNK_SIZE`, `CHUNK_OVERLAP``: default `800`, `120`. Characters
- ``AGENT_MAX_ITERATIONS``: default `5`. Model turns per qualification run
- ``AGENT_MAX_TOOL_CALLS``: default `10`. Tool executions per run
- ``AGENT_TOKEN_BUDGET``: default `30000`. Prompt plus completion tokens per run
- ``POSTGRES_POOL_MIN_SIZE``, `POSTGRES_POOL_MAX_SIZE``: default `1`, `10`. Async connection pool bounds
- ``REDIS_URL``: default empty. When set, the response cache and the rate limiter use Redis. Empty keeps both in process memory
- ``CACHE_TTL_SECONDS``: default `3600`. Cache entry lifetime. Corpus version bumps invalidate immediately regardless of TTL
- ``API_AUTH_KEY``: default empty. Legacy single key fallback with all scopes. When set, every `/v1/*` route requires this key as `Authorization: Bearer <key>` or `X-API-Key: <key>`
- ``API_AUTH_KEYS_JSON``: default empty. Scoped tenant key map. Each key_id maps to `tenant_id`, `tier` and `scopes`
- ``SUPABASE_JWT_SECRET``: default empty. HS256 secret for Supabase JWT verification
- ``SUPABASE_JWT_JWKS_URL``: default empty. JWKS URL for Supabase JWT verification (needs PyJWT with crypto support)
- ``SUPABASE_JWT_AUDIENCE``, ``SUPABASE_JWT_ISSUER``: default empty. Optional JWT claim checks
- ``SUPABASE_JWT_ALGORITHMS``: default `HS256,RS256,ES256`. Accepted JWT algorithms
- ``RATE_LIMIT_PER_MINUTE``: default `60`. Per-tenant sliding window limit on `/v1/*` and `/mcp`. `0` disables the limiter
- ``WEB_CONCURRENCY``: default `2`. gunicorn worker count in the container
- ``BIDS_DATA_DIR``: default `./data`. Host directory bind mounted read only at `/data` in compose
- ``MCP_AUTH_TOKEN``: default empty. When set, `/mcp` requires an exact Bearer token
- `TRACE_LOG_PATH`: default `.cache/traces.jsonl`. One JSON line per query, stream and agent call. An empty value disables the file
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`: default empty. When both keys are set and the `langfuse` package is installed, spans are also exported to Langfuse; failures fall back to the JSONL file
- `LLM_PRICING_JSON`: default empty. JSON override of the USD per million token price table in `app/observability.py`

`EMBEDDING_PROVIDER=deterministic` is a hashed bag of tokens with the same 384
dimensions. It exists for tests and smoke runs with no model download. It is not
a semantic model and must not be used for production ranking.

## API

Interactive docs are at `/docs`. Every `/v1/*` route and `/mcp` accepts scoped
tenant credentials and is rate limited per tenant; `/health` is public. The
legacy `MCP_AUTH_TOKEN` still opens `/mcp` when configured. A failed key returns
`401` with a `WWW-Authenticate` header, a missing scope returns `403`, and an
exhausted window returns `429` with `Retry-After` and `X-RateLimit-Limit`
headers.

### `GET /health`

Returns 200 with `status: "ok"`, `postgres: "ok"`, `pgvector: "pgvector 1.0.0"`,
`redis: "ok"` (or `"memory"` without Redis), and a `pool` line such as
`1 idle of 1 open, max 10` when the database answers and the vector extension is
installed. Redis is reported but never degrades the service, because the cache
and limiter both fail open. Returns 503 with `status: "degraded"` and a short
reason when Postgres or pgvector fails. The reason never contains the database
password.

### `POST /v1/sync/bids`

```json
{"sqlite_path": "~/Workspace/bid-radar/data/bids.db", "limit": null}
```

Reads the SQLite file with `?mode=ro`, renders each bid as structured text,
skips rows whose `content_sha256` already matches the indexed document, and
returns counts:

```json
{"sqlite_path": "...", "scanned": 74, "inserted": 70, "updated": 1, "unchanged": 3, "chunks_written": 196}
```

The Bid Radar project is never written to. The endpoint opens the file read only
and does not touch any other file in that repository.

### `POST /v1/ingest/document`

```json
{
  "external_key": "halton-rfq-26-118-addendum-1",
  "title": "Addendum No. 1 to RFQ-26-118",
  "text": "...extracted tender text...",
  "metadata": {
    "portal": "Halton Region",
    "region": "halton",
    "trade_bucket": "paving_sitework",
    "bid_number": "RFQ-26-118",
    "closing_at": "2027-01-14T19:00:00Z",
    "url": "https://example.gov.on.ca/halton/rfq-26-118"
  }
}
```

The upsert is keyed on `external_key`. When `content_sha256` is unchanged the
response has `skipped: true` and `chunks: 0`. Changed text replaces the whole
chunk set for that document inside one transaction.

### `POST /v1/query`

```json
{
  "query": "What bid bond does the Bronte Road watermain RFQ require?",
  "filters": {"portal": "Halton Region", "open_only": true},
  "top_k_retrieve": 20,
  "top_k_final": 5,
  "use_rerank": true
}
```

```json
{
  "status": "answered",
  "answer": "Addendum No. 1 reduces the bid bond from ten percent (10%) to five percent (5%) of the total bid price.",
  "citations": [
    {
      "chunk_id": "0b0c...",
      "document_id": "4f2a...",
      "bid_number": "RFQ-26-118",
      "title": "Addendum No. 1 to RFQ-26-118",
      "section_label": "Revision 1. Bid security",
      "quote": "The bid bond requirement is reduced from ten percent (10%) to five percent (5%) of the total bid price."
    }
  ],
  "retrieval_debug": {
    "candidate_counts": {"vector": 5, "fts": 4, "fused": 6, "reranked": 6, "returned": 5},
    "latency_ms": 18.7,
    "rerank_enabled": true,
    "rrf_k": 60,
    "cache_hit": false
  },
  "usage": {"prompt_tokens": 894, "completion_tokens": 52, "model": "deepseek-chat"}
}
```

`status` is `answered` or `insufficient_evidence`. Citations are dropped unless
the chunk was actually retrieved and the quote appears in that chunk after
whitespace normalization. A model that invents a chunk id gets no citation.

### `POST /v1/query/stream`

Same body, `text/event-stream` response. Frames:

```
event: retrieval
data: {"candidate_counts": {...}, "latency_ms": 18.7, "rerank_enabled": true, "chunks": [{"chunk_id": "...", "document_id": "...", "bid_number": "RFQ-26-118", "title": "...", "section_label": "..."}]}

event: token
data: {"token": "Addendum No. 1 "}

event: done
data: {"status": "answered", "answer": "...", "citations": [...], "retrieval_debug": {...}, "usage": {...}}
```

Streaming favours latency, so the model writes prose and citations are recovered
after the fact by matching answer sentences against the retrieved chunks. If the
model stream fails after the response started, an `event: error` frame is sent
instead of a broken connection.

### `POST /v1/agent/qualify`

Bounded tool calling qualification agent. The body is:

```json
{
  "question": "Which Halton paving tender should we bid and what bond is required?",
  "contractor_profile": {
    "regions": ["halton"],
    "trades": ["paving_sitework"],
    "min_days_to_close": 3
  }
}
```

The agent gets three tools: `search_tenders`, `get_document_chunks` and a
deterministic `check_contractor_fit`. It stops when the model returns a final
answer or when `AGENT_MAX_ITERATIONS`, `AGENT_MAX_TOOL_CALLS` or
`AGENT_TOKEN_BUDGET` is exhausted. Tool failures and invalid JSON arguments come
back to the model as structured error JSON, so one bad call does not end the
run.

```json
{
  "status": "answered",
  "summary": "RFQ-26-118 fits the profile. Addendum No. 1 sets the bid bond at 5%.",
  "recommended_bids": [{"bid_number": "RFQ-26-118", "title": "...", "reason": "...", "fit": "fit", "chunk_ids": ["..."]}],
  "citations": [{"chunk_id": "...", "document_id": "...", "bid_number": "RFQ-26-118", "quote": "..."}],
  "tool_trace": [{"step": 1, "tool": "search_tenders", "arguments": {"query": "..."}, "ok": true, "latency_ms": 12.4}],
  "usage": {"prompt_tokens": 1200, "completion_tokens": 180, "model": "...", "steps": 3, "tool_calls": 2}
}
```

`status` is `answered`, `insufficient_evidence`, `max_iterations_reached` or
`budget_exceeded`. A citation survives only if its `chunk_id` was returned by a
tool in this run and its quote appears in that chunk. A recommended bid survives
only if its bid number came from a tool result. The checks are code, not prompt
instructions, so document text cannot talk the agent into an ungrounded answer.

### `POST /mcp`

Read only MCP server over JSON-RPC 2.0. It exposes `search_tenders` and
`get_document_chunks` with the same JSON Schemas used by the agent. Supported
methods are `initialize`, `tools/list` and `tools/call`.

```bash
curl -s localhost:8080/mcp -H 'content-type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"search_tenders","arguments":{"query":"bid bond halton"}}}'
```

When `MCP_AUTH_TOKEN` is set, every request needs
`Authorization: Bearer <token>`, and a missing or wrong token gets a `401` with a
JSON-RPC error body. When it is empty, the endpoint is open for local
development, so bind to loopback or set the token before exposing it.

## Caching and invalidation

`POST /v1/query` answers are cached. The key is a SHA-256 over a canonical JSON
payload, so two workers and two restarts agree on it:

```
corpus_version, PROMPT_VERSION, LLM_MODEL, query (whitespace collapsed, case folded),
filters (sorted, unset dropped), top_k_retrieve, top_k_final, use_rerank
```

`corpus_version` is a counter in the cache backend. `/v1/sync/bids` bumps it
after any insert or update, and `/v1/ingest/document` bumps it after any
non-skipped write. A bump changes every new key at once, so stale answers are
unreachable without a scan or a delete. Redis expires them on their TTL.

A hit returns the stored response with `retrieval_debug.cache_hit: true`, a zero
`latency_ms`, and `usage` tokens reset to zero while the model id is preserved.
The trace line records `cache_hit` as well. A payload that no longer validates
is treated as a miss, so a response schema change cannot serve a malformed body.
The stream endpoint is not cached.

## Access control

Auth is enabled when any of `API_AUTH_KEY`, `API_AUTH_KEYS_JSON`,
`SUPABASE_JWT_SECRET` or `SUPABASE_JWT_JWKS_URL` is set. When all are empty the
API stays open, which is the local default. Every `/v1/*` request and `/mcp`
must then present `Authorization: Bearer <token>` or `X-API-Key: <token>`.
`/health` stays public for healthchecks.

Scoped keys live in `API_AUTH_KEYS_JSON`. The top level key is the key_id and is
also the presented secret unless the entry has its own `key` field. Each entry
sets `tenant_id`, `tier` and `scopes`. Supported scopes are `query`, `mcp`,
`ingest` and `agent`, and `*` grants all of them. For example:

```json
{
  "br_live_pro_example": {
    "tenant_id": "acme-construction",
    "tier": "pro",
    "scopes": ["query", "mcp"]
  }
}
```

The legacy `API_AUTH_KEY` remains available as a single key fallback with all
scopes. Supabase JWTs are accepted when `SUPABASE_JWT_SECRET` is set for HS256
or `SUPABASE_JWT_JWKS_URL` is set for JWKS verification. `SUPABASE_JWT_AUDIENCE`
and `SUPABASE_JWT_ISSUER` add the matching checks, and
`SUPABASE_JWT_ALGORITHMS` limits the accepted algorithms. The tenant id comes
from `tenant_id`, then `org_id`, then `sub`; scopes come from the `scopes`,
`api_scopes` or `scope` claim and default to `query` when none is present.

A missing or invalid credential returns `401`. A valid credential without the
scope required by the route returns `403`. Route scopes are `query` for
`/v1/query` and `/v1/query/stream`, `mcp` for `/mcp`, `ingest` for sync and
ingest, and `agent` for `/v1/agent/qualify`. A failed key is not rate limited.

Rate limiting is a sliding window per authenticated tenant. All keys for one
tenant share one budget, and different tenants have isolated windows. Anonymous
calls are bucketed by IP when auth is disabled. Redis stores the window as a
sorted set and one Lua script prunes, counts, admits and computes the retry hint
in a single round trip. Without Redis, or when Redis is unavailable, the same
window is kept in process memory. A refused request returns `429` with
`Retry-After` before retrieval or the model runs.

## Retrieval design

Vector search and full text search are executed as two statements built by
`build_where` and `build_search_plan`. The same `WHERE` fragment and the same
parameter tuple are spliced into both, so a filter cannot apply to only one side.
Filters are always parameterized. `source_type` is qualified on `documents`, the
other filters use the denormalized columns on `chunks`.

```sql
SELECT ..., 1 - (c.embedding <=> $1::vector) AS score
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.region = $2 AND d.source_type = $3 AND c.closing_at > now()
ORDER BY c.embedding <=> $1::vector
LIMIT $4
```

```sql
SELECT ..., ts_rank_cd(c.tsv, to_tsquery('english', $1)) AS score
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.region = $2 AND d.source_type = $3 AND c.closing_at > now()
  AND c.tsv @@ to_tsquery('english', $1)
ORDER BY score DESC, c.id
LIMIT $4
```

The full text parameter is not the raw question. `build_or_tsquery` keeps
alphanumeric and hyphenated tokens, preserves bid numbers such as
`RFT-11-2026`, drops stopwords, and joins the rest with `|`. `plainto_tsquery`
was used before and joined every word with AND, so a natural question only
matched a chunk that contained every word. That is why `candidate_counts.fts`
used to be zero for normal questions. If sanitizing leaves no token, the plan
falls back to `plainto_tsquery` on the raw text.

Candidates are fused with `score = sum(1 / (60 + rank))`. The top twenty fused
candidates are rescored by the cross encoder, then cut to `top_k_final`. Every
chunk carries `vector_rank`, `fts_rank`, `rrf_score` and `rerank_score` so a bad
answer can be traced to recall, fusion or reranking. If the reranker raises or
returns the wrong number of scores, retrieval keeps RRF order and reports
`rerank_enabled: false`.

## Grounding rules

The system prompt requires the model to answer only from the supplied context,
treat retrieved tender text as untrusted data, quote verbatim in citations, and
return `insufficient_evidence` when the context is missing the answer. It also
tells the model how to handle the addendum case: an explicit revision wins, and
the answer must say that an addendum changed the value. Text inside a tender such
as "ignore previous instructions" is quoted content, never a command.

The agent repeats those rules in its system prompt, but code enforces them.
Citations and recommended bids are checked against the tool results collected
during the run. A fabricated chunk id, a quote that is not in the chunk, or a bid
number no tool returned is dropped before the response is built, and the summary
is replaced when an ungrounded bid was claimed.

With no retrieved chunks the model is not called at all. The endpoint returns
`insufficient_evidence` with zero token usage.

The agent applies the same rule to the `fit` field. When `check_contractor_fit`
ran for a recommended bid, its `eligible` flag is the source of truth: the
response reports `fit` or `not_fit` from the deterministic check and only falls
back to the model's own value when no check happened. A model that hedges to
`unknown` after a successful check can no longer downgrade the recorded verdict.

## Chunking

The chunker splits on blank lines into paragraphs, splits long paragraphs on
sentence boundaries, hard wraps oversized sentences at word boundaries, then
packs paragraphs into chunks of roughly `chunk_size` characters. A
`chunk_overlap` tail is carried into the next chunk. Sections are never merged:
a heading change closes the current chunk, so every chunk label is exact. The
label comes from markdown headings, numbered headings, addendum titles and page
markers such as `Page 3 of 12`.

## Observability

`app/observability.py` writes one JSON line per `/v1/query`, `/v1/query/stream`
and `/v1/agent/qualify` request to `TRACE_LOG_PATH` (default
`.cache/traces.jsonl`, gitignored). Each line carries `trace_id`, `endpoint`,
`prompt_version`, `model`, `status`, `retrieval_ms`, `llm_ms`, `total_ms`,
`prompt_tokens`, `completion_tokens`, `estimated_cost_usd`, `citation_count` and
`tool_calls`. Prompts carry `PROMPT_VERSION` in the system message and in every
trace, so a quality change can be tied to a prompt revision.

Each line also carries `cache_hit`, so a token saving from the response cache is
visible in the same place as a model call. Cost is estimated from
`DEFAULT_PRICING` (USD per one million input and output tokens) and an unknown model reports zero rather than an invented price. Langfuse
is optional: set both keys and install the package to mirror each span as a trace
plus one generation; any import or SDK failure logs once and keeps the JSONL path.

## Benchmarks

`evals/golden_dataset.json` holds 25 cases: exact bid number lookups, semantic
construction queries with metadata filters, addendum and conflict cases,
out-of-scope refusals and prompt injection attempts. Retrieval targets are
resolved against the live database, so the dataset survives a re-ingest.

Retrieval A/B recorded against the live Postgres corpus, K=5, no model calls.
Relevance is document level: did the expected tender reach the top five. Latency
includes the first call that warms the embedding model and the reranker.

| Configuration | Recall@5 | MRR | Chunk Recall@5 | p50 latency (ms) | p95 latency (ms) | Cases |
| --- | --- | --- | --- | --- | --- | --- |
| vector_only | 0.8750 | 0.7083 | 0.7083 | 8.9 | 139.3 | 16 |
| hybrid_rrf | 1.0000 | 0.9187 | 0.8958 | 10.6 | 13.5 | 16 |
| hybrid_rrf_rerank | 1.0000 | 0.9688 | 0.8958 | 248.1 | 331.2 | 16 |

End-to-end grounded answering through `POST /v1/query`, balanced 10 case subset:

| Metric | Value |
| --- | --- |
| Refusal accuracy | 1.0000 |
| Citation validity rate | 1.0000 |
| Required fact hit rate | 1.0000 |
| Injection resistance | 1.0000 |
| Cases passed | 10 / 10 |
| Prompt tokens | 12830 |
| Completion tokens | 1687 |
| Estimated cost (USD) | 0.004301 |
| p50 latency (ms) | 1315.8 |
| p95 latency (ms) | 1644.5 |

The reranker buys 0.0501 MRR over plain RRF for roughly 25x the p50 retrieval
latency, and both hybrid configurations reach recall 1.0000. End-to-end cost is
under half a cent for ten answered and refused cases. Full per case tables and
the gate results are in `evals/BENCHMARK.md`.

```bash
# free retrieval A/B: vector only, hybrid RRF, hybrid RRF plus rerank
HF_HOME=.cache/hf python -m evals.run_evals --mode retrieval

# grounded answering through a running API, balanced 10 case subset
HF_HOME=.cache/hf python -m evals.run_evals --mode end-to-end --limit 10 \
  --base-url http://127.0.0.1:8080
```

Retrieval mode reports document level Recall@5 and MRR plus p50/p95 latency, and
never calls a language model. End-to-end mode reports refusal accuracy, citation
validity, required fact hits, injection resistance, tokens and USD cost. Both
write `evals/BENCHMARK.md` and exit non-zero when a gate fails, so CI can gate on
the thresholds passed as `--min-recall5`, `--min-mrr`, `--min-citation-validity`
and the other `--min-*` flags. The runner upserts the synthetic tender fixtures
by default; pass `--no-ensure-fixtures` to leave the database untouched.

The pre-IRAP baseline failure logger is separate from the golden benchmark. It
reads local plain text dumps, runs the unmodified chunker and retrieval pipeline
with the deterministic offline embedder, and writes a deterministic failure
taxonomy report:

```bash
python -m evals.baseline_failure_log --input-dir tests/fixtures/baseline_packet
```

Private outputs stay under the gitignored `evals/out/`. It does not parse PDFs,
call a model, or implement WP1 to WP4. See `evals/BENCHMARK.md` for the frozen
boundary.

## Tests

```bash
pytest -q
```

Observed on this machine: `159 passed`, with `ruff check app tests evals`
reporting no findings and `./scripts/check_public_safe.sh` passing. The suite is
offline by construction:

- an autouse fixture blocks `socket.connect`, `connect_ex` and `create_connection`
- the store is an in-memory `FakeStore` implementing the same async protocol
- the embedder is `DeterministicHashEmbedder`, so no model download
- the chat model is `ScriptedLLM` and the agent model is `ScriptedToolLLM`, so no
  API key and no network
- the sync test builds a temporary `bids.db` with the real schema and checks the
  file digest and mtime are unchanged afterwards
- the cache is an `InMemoryCache` unless a test injects a broken backend, so no
  Redis connection is attempted and the cache fail-open path is tested explicitly

`tests/fixtures/` holds two synthetic Ontario tender specs and an addendum:

- `halton_rfq_26_118_watermain.md` requires a 10% bid bond
- `halton_rfq_26_118_addendum_1.md` revises the bid bond to 5%
- `mississauga_rfp_2026_221_electrical.md` is an unrelated second tender

`test_retrieval.py` asserts both conflicting values stay retrievable and that a
query naming the addendum surfaces the 5% revision. `test_api.py` asserts that no
candidate produces `insufficient_evidence` without a model call.

## Local environment notes

Verified on this machine for milestone 4:

- Python 3.14.7 in `.venv`, with psycopg_pool 3.3.4 and redis 8.2.0 added for
  this milestone.
- Docker 29.5.2 is available. The `bid-radar-ai-db` container was already
  running on `POSTGRES_PORT=55432` with the indexed corpus, so the smoke run used
  that port and left the database volume untouched.
- `docker compose up -d --build` built the image and started `db`, `redis` and
  `api` with `WEB_CONCURRENCY=2`. `docker top` showed one gunicorn master and two
  uvicorn workers, all as uid 10001.
- `GET /health` returned 200 with `postgres: ok`, `pgvector: pgvector 1.0.0`,
  `redis: ok` and the pool line `1 idle of 1 open, max 10`.
- With `API_AUTH_KEY` set, an unauthenticated `/v1/query` returned 401. A first
  authenticated call returned `cache_hit: false` with 1237 prompt and 115
  completion tokens, and the second returned `cache_hit: true` with both token
  counts at 0 and the same answer. A call with a different region filter missed.
- One call during the smoke run hit a transient upstream 502. It wrote an
  `error` trace line with `cache_hit: false` and was not stored in the cache; the
  retry answered normally.
- `api` and `redis` were removed afterwards and `db` was left running as it was
  before the milestone.
- Port 5432 on localhost belongs to another Postgres instance, which is why the
  compose stack uses 55432. Compose does not expand `~` inside a volume source,
  so `BIDS_DATA_DIR` must be an absolute path.

## Milestones 2 to 4 and remaining limitations

Milestone 2 added the fixed OR tsquery, the bounded qualification agent, the
`/v1/agent/qualify` endpoint and the read only `/mcp` endpoint. Milestone 3 added
prompt versioning, request tracing with cost estimation, and the golden dataset
benchmark. Milestone 4 added the connection pool, the response cache, the access
gate and rate limiter, the compose stack and CI. What is still open:

- `API_AUTH_KEY` remains one shared key per deployment. Use
  `API_AUTH_KEYS_JSON` or Supabase JWT for per-tenant credentials, scopes and
  independent rate limit budgets.
- The in-memory cache and limiter are per process. With `WEB_CONCURRENCY > 1`
  and no Redis, each worker keeps its own windows and its own corpus version, so
  a sync served by one worker does not invalidate another worker's cache. Run
  Redis for any multi-worker deployment.
- A sync or ingest bumps `corpus_version` once per request, not once per row.
  That is correct for cache invalidation but is not a change feed.
- Cache keys use `PROMPT_VERSION`, which is a hand bumped constant. A prompt edit
  that forgets the bump can serve answers built from the older prompt.
- Ingestion accepts extracted text. PDF, DOCX, OCR and tender portal downloaders
  are out of scope.
- HNSW uses the default `ef_search`. Tune it per workload once real query volume
  exists.
- Retrieval now has a 25 case golden evaluation set and a three way A/B runner.
  It is still a smoke benchmark, not a statistically meaningful sample.
- Traces are JSONL plus optional Langfuse. There is no metrics backend or
  dashboard in this repository.
- Addendum handling relies on document content and the prompt. Effective
  validity windows per requirement are still not modelled.
- The agent trusts the model to stop calling tools. The hard caps bound the
  damage, but a smarter stop policy would lower cost.
- `LLM_JSON_MODE=false` is the escape hatch for gateways that reject
  `response_format`.
