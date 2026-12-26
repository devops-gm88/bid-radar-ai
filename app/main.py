"""FastAPI application.

The app is assembled by ``create_app`` so tests can inject a fake store, a
deterministic embedder and a fake chat model without patching module globals.
Nothing here connects to Postgres at import time: the pool opens on lifespan
startup and ``GET /health`` reports the failure instead of crashing the process.

Every ``/v1/*`` route goes through ``api_access``: scoped credential
authentication followed by per-tenant rate limiting. ``GET /health`` stays
public so a container healthcheck needs no secret. ``/mcp`` accepts the legacy
``MCP_AUTH_TOKEN`` or an API credential with the ``mcp`` scope.

Endpoints:
    GET  /health                Postgres and pgvector reachability
    POST /v1/sync/bids          ingest changed rows from the Bid Radar SQLite file
    POST /v1/ingest/document    upsert one tender document
    POST /v1/query              structured answer with citations
    POST /v1/query/stream       same retrieval, streamed answer over SSE
    POST /v1/agent/qualify      bounded tool calling qualification agent
    POST /mcp                   read only MCP tools over JSON-RPC 2.0
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from .agent import QualificationAgent
from .cache import CacheBackend, build_cache, build_cache_key
from .config import Settings
from .db import Store, StoreUnavailable
from .embeddings import Embedder, EmbeddingError, build_embedder
from .ingest import ingest_document, sync_from_bids_db
from .llm import (
    ChatModel,
    LLMError,
    LLMOutputError,
    ToolCallingModel,
    answer_query,
    build_llm,
    stream_answer,
)
from .mcp import bearer_matches, build_mcp_router, mcp_error_response
from .observability import PROMPT_VERSION, Tracer
from .reranker import Reranker, build_reranker
from .retrieval import Filters, HybridRetriever
from .schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QualificationRequest,
    QualificationResponse,
    QueryRequest,
    QueryResponse,
    SyncRequest,
    SyncResponse,
    Usage,
)
from .security import (
    SCOPE_AGENT,
    SCOPE_INGEST,
    SCOPE_MCP,
    SCOPE_QUERY,
    ApiAuthenticator,
    AuthPrincipal,
    RateLimiter,
    build_rate_limiter,
    client_identifier,
    extract_api_key,
    tenant_identifier,
)
from .tools import ToolRunner

logger = logging.getLogger(__name__)


@dataclass
class AppContext:
    settings: Settings
    store: Store
    embedder: Embedder
    reranker: Reranker
    llm: ChatModel
    retriever: HybridRetriever
    agent_model: ToolCallingModel
    agent: QualificationAgent
    tool_runner: ToolRunner
    tracer: Tracer
    cache: CacheBackend
    rate_limiter: RateLimiter | None
    authenticator: ApiAuthenticator


def sse(event: str, data: Any) -> str:
    """Format one Server-Sent Event frame."""
    payload = json.dumps(data, default=str, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def get_context(request: Request) -> AppContext:
    return request.app.state.context


_ROUTE_SCOPES = {
    "/v1/query": SCOPE_QUERY,
    "/v1/query/stream": SCOPE_QUERY,
    "/v1/agent/qualify": SCOPE_AGENT,
    "/v1/sync/bids": SCOPE_INGEST,
    "/v1/ingest/document": SCOPE_INGEST,
}


async def authenticate_and_limit(
    request: Request, ctx: AppContext, required_scope: str
) -> AuthPrincipal | None:
    """Authenticate, check the route scope, then spend tenant rate budget.

    Authentication runs before the limiter so a wrong key cannot burn a client's
    budget. The 429 carries ``Retry-After`` so a well behaved client backs off
    instead of retrying immediately.
    """
    authenticator = ctx.authenticator
    presented = extract_api_key(request.headers)
    principal: AuthPrincipal | None = None
    if authenticator.enabled:
        principal = authenticator.authenticate(presented)
        if principal is None:
            raise HTTPException(
                status_code=401,
                detail="missing or invalid API key",
                headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
            )
        if required_scope and not principal.has_scope(required_scope):
            raise HTTPException(
                status_code=403,
                detail=f"missing required scope: {required_scope}",
                headers={"WWW-Authenticate": 'Bearer error="insufficient_scope"'},
            )
    limiter = ctx.rate_limiter
    if limiter is None:
        return principal
    host = request.client.host if request.client else ""
    if principal is not None:
        bucket = tenant_identifier(principal.tenant_id)
    else:
        bucket = client_identifier(host, presented)
    decision = await limiter.check(bucket)
    if not decision.allowed:
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={
                "Retry-After": str(decision.retry_after_s),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
            },
        )
    return principal


async def api_access(request: Request, ctx: AppContext = Depends(get_context)) -> None:
    """Guard every ``/v1/*`` route with the scope mapped to its path."""
    scope = _ROUTE_SCOPES.get(request.url.path, SCOPE_QUERY)
    await authenticate_and_limit(request, ctx, scope)


def _cached_response(payload: str) -> QueryResponse | None:
    """Rebuild a cached answer as a hit with no token spend.

    A payload that no longer validates is treated as a miss, so a schema change
    invalidates the cache instead of serving a malformed body.
    """
    try:
        response = QueryResponse.model_validate_json(payload)
    except ValidationError:
        return None
    response.retrieval_debug.cache_hit = True
    response.retrieval_debug.latency_ms = 0.0
    response.usage = Usage(model=response.usage.model)
    return response


def create_app(
    settings: Settings | None = None,
    *,
    store: Store | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm: ChatModel | None = None,
    agent_model: ToolCallingModel | None = None,
    cache: CacheBackend | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    authenticator = ApiAuthenticator.from_settings(settings)
    if store is None:
        from .db import build_store

        store = build_store(settings)
    cache = cache or build_cache(settings)
    rate_limiter = rate_limiter or build_rate_limiter(settings)
    embedder = embedder or build_embedder(settings)
    reranker = reranker or build_reranker(settings)
    llm = llm or build_llm(settings)
    retriever = HybridRetriever(
        store,
        embedder,
        reranker,
        rrf_k=settings.rrf_k,
        rerank_enabled=settings.rerank_enabled,
    )
    if agent_model is None:
        agent_model = llm if isinstance(llm, ToolCallingModel) else build_llm(settings)
    tool_runner = ToolRunner(retriever=retriever, store=store)
    agent = QualificationAgent(
        retriever=retriever,
        store=store,
        model=agent_model,
        model_name=settings.llm_model,
        max_iterations=settings.agent_max_iterations,
        max_tool_calls=settings.agent_max_tool_calls,
        token_budget=settings.agent_token_budget,
        runner=tool_runner,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        open_hook = getattr(store, "open", None)
        if open_hook is not None:
            try:
                await open_hook()
            except Exception:
                # A pool that cannot warm must not stop the process: /health
                # reports the failure and requests keep retrying.
                logger.warning("connection pool did not open during startup", exc_info=True)
        yield
        for close_hook in (
            getattr(cache, "close", None),
            getattr(rate_limiter, "close", None),
            getattr(store, "close", None),
        ):
            if close_hook is None:
                continue
            try:
                await close_hook()
            except Exception:  # shutdown must not raise
                logger.debug("shutdown hook failed", exc_info=True)
        close_hook = getattr(llm, "aclose", None)
        if close_hook is not None:
            try:
                await close_hook()
            except Exception:
                logger.debug("llm close failed during shutdown", exc_info=True)
        if agent_model is not llm:
            close_hook = getattr(agent_model, "aclose", None)
            if close_hook is not None:
                try:
                    await close_hook()
                except Exception:
                    logger.debug("agent model close failed during shutdown", exc_info=True)

    app = FastAPI(
        title="Bid Radar AI",
        version="0.1.0",
        summary="Hybrid retrieval and structured extraction over Ontario municipal tenders",
        lifespan=lifespan,
    )
    app.state.context = AppContext(
        settings=settings,
        store=store,
        embedder=embedder,
        reranker=reranker,
        llm=llm,
        retriever=retriever,
        agent_model=agent_model,
        agent=agent,
        tool_runner=tool_runner,
        tracer=Tracer.from_settings(settings),
        cache=cache,
        rate_limiter=rate_limiter,
        authenticator=authenticator,
    )
    async def mcp_guard(request: Request) -> JSONResponse | None:
        ctx = app.state.context
        legacy_enforced = bool(ctx.settings.mcp_auth_token)
        if legacy_enforced and bearer_matches(request, ctx.settings.mcp_auth_token):
            return None
        if not ctx.authenticator.enabled:
            if legacy_enforced:
                return mcp_error_response(
                    401,
                    -32001,
                    "Unauthorized",
                    {"WWW-Authenticate": "Bearer"},
                )
            return None
        try:
            await authenticate_and_limit(request, ctx, SCOPE_MCP)
        except HTTPException as exc:
            if exc.status_code == 401:
                code = -32001
            elif exc.status_code == 403:
                code = -32003
            elif exc.status_code == 429:
                code = -32029
            else:
                code = -32603
            headers = dict(exc.headers or {})
            return mcp_error_response(exc.status_code, code, str(exc.detail), headers)
        return None

    app.include_router(
        build_mcp_router(tool_runner, settings.mcp_auth_token, guard=mcp_guard)
    )

    @app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    async def health(ctx: AppContext = Depends(get_context)) -> Any:
        try:
            redis_status = await asyncio.wait_for(ctx.cache.health(), timeout=2.0)
        except Exception:
            redis_status = "unavailable"
        try:
            report = await asyncio.wait_for(ctx.store.health(), timeout=5.0)
        except TimeoutError:
            body = HealthResponse(
                status="degraded", postgres="timeout", pgvector="unknown",
                redis=redis_status, detail="health check timed out",
            )
            return JSONResponse(status_code=503, content=body.model_dump())
        except StoreUnavailable as exc:
            body = HealthResponse(
                status="degraded", postgres="unavailable", pgvector="unknown",
                redis=redis_status, detail=str(exc),
            )
            return JSONResponse(status_code=503, content=body.model_dump())
        except Exception as exc:  # unexpected driver failure still must answer
            body = HealthResponse(
                status="degraded", postgres="error", pgvector="unknown",
                redis=redis_status, detail=str(exc)[:300],
            )
            return JSONResponse(status_code=503, content=body.model_dump())

        if report.pgvector == "missing":
            body = HealthResponse(
                status="degraded",
                postgres=report.postgres,
                pgvector=report.pgvector,
                database=report.database,
                redis=redis_status,
                pool=report.pool,
                detail="the pgvector extension is not installed in this database",
            )
            return JSONResponse(status_code=503, content=body.model_dump())
        return HealthResponse(
            status="ok",
            postgres=report.postgres,
            pgvector=report.pgvector,
            database=report.database,
            redis=redis_status,
            pool=report.pool,
        )

    @app.post("/v1/sync/bids", response_model=SyncResponse)
    async def sync_bids(
        body: SyncRequest,
        ctx: AppContext = Depends(get_context),
        _access: None = Depends(api_access),
    ) -> SyncResponse:
        path = Path(body.sqlite_path).expanduser() if body.sqlite_path else ctx.settings.bids_db_path
        if not path.is_file():
            raise HTTPException(status_code=400, detail=f"SQLite database not found: {path}")
        try:
            report = await sync_from_bids_db(
                path,
                store=ctx.store,
                embedder=ctx.embedder,
                limit=body.limit,
                chunk_size=ctx.settings.chunk_size,
                chunk_overlap=ctx.settings.chunk_overlap,
                batch_size=ctx.settings.embedding_batch_size,
            )
        except sqlite3.Error as exc:
            raise HTTPException(status_code=400, detail=f"SQLite read failed: {exc}") from exc
        except EmbeddingError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except StoreUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if report.inserted or report.updated:
            await ctx.cache.bump_corpus_version()
        return SyncResponse(
            sqlite_path=report.sqlite_path,
            scanned=report.scanned,
            inserted=report.inserted,
            updated=report.updated,
            unchanged=report.unchanged,
            chunks_written=report.chunks_written,
        )

    @app.post("/v1/ingest/document", response_model=IngestResponse)
    async def ingest(
        body: IngestRequest,
        ctx: AppContext = Depends(get_context),
        _access: None = Depends(api_access),
    ) -> IngestResponse:
        metadata = body.metadata.model_dump(mode="json")
        try:
            report = await ingest_document(
                external_key=body.external_key,
                title=body.title,
                text=body.text,
                metadata=metadata,
                store=ctx.store,
                embedder=ctx.embedder,
                chunk_size=ctx.settings.chunk_size,
                chunk_overlap=ctx.settings.chunk_overlap,
                batch_size=ctx.settings.embedding_batch_size,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except EmbeddingError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except StoreUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if not report.skipped:
            await ctx.cache.bump_corpus_version()
        return IngestResponse(
            document_id=report.document_id,
            chunks=report.chunks,
            skipped=report.skipped,
            content_sha256=report.content_sha256,
        )

    @app.post("/v1/query", response_model=QueryResponse)
    async def query(
        body: QueryRequest,
        ctx: AppContext = Depends(get_context),
        _access: None = Depends(api_access),
    ) -> QueryResponse:
        span = ctx.tracer.start("POST /v1/query", model=ctx.settings.llm_model)
        filters = Filters(
            region=body.filters.region,
            portal=body.filters.portal,
            trade_bucket=body.filters.trade_bucket,
            source_type=body.filters.source_type,
            open_only=body.filters.open_only,
        )
        try:
            corpus_version = await ctx.cache.corpus_version()
        except Exception:  # the cache is an optimization, never a dependency
            logger.debug("corpus version read failed", exc_info=True)
            corpus_version = 0
        cache_key = build_cache_key(
            corpus_version=corpus_version,
            prompt_version=PROMPT_VERSION,
            model=ctx.settings.llm_model,
            query=body.query,
            filters={
                "region": filters.region,
                "portal": filters.portal,
                "trade_bucket": filters.trade_bucket,
                "source_type": filters.source_type,
                "open_only": filters.open_only,
            },
            top_k_retrieve=body.top_k_retrieve,
            top_k_final=body.top_k_final,
            use_rerank=body.use_rerank,
        )
        try:
            cached = await ctx.cache.get(cache_key)
        except Exception:
            logger.debug("cache read failed", exc_info=True)
            cached = None
        try:
            if cached is not None:
                cached_response = _cached_response(cached)
                if cached_response is not None:
                    span.cache_hit = True
                    span.status = cached_response.status
                    span.citation_count = len(cached_response.citations)
                    return cached_response
            retrieval_started = time.perf_counter()
            try:
                outcome = await ctx.retriever.retrieve(
                    body.query,
                    filters=filters,
                    top_k_retrieve=body.top_k_retrieve,
                    top_k_final=body.top_k_final,
                    use_rerank=body.use_rerank,
                )
            except StoreUnavailable as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except EmbeddingError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            span.retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000.0, 3)
            llm_started = time.perf_counter()
            try:
                response = await answer_query(
                    query=body.query,
                    chunks=outcome.chunks,
                    llm=ctx.llm,
                    retrieval_debug=outcome.debug,
                    model_name=ctx.settings.llm_model,
                )
            except LLMOutputError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            except LLMError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            span.llm_ms = round((time.perf_counter() - llm_started) * 1000.0, 3)
            span.record_usage(
                response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.model
            )
            span.citation_count = len(response.citations)
            span.status = response.status
            try:
                await ctx.cache.set(
                    cache_key,
                    response.model_dump_json(),
                    ctx.settings.cache_ttl_seconds,
                )
            except Exception:
                logger.debug("cache write failed", exc_info=True)
            return response
        except HTTPException:
            span.status = "error"
            raise
        except Exception:
            span.status = "error"
            raise
        finally:
            span.finish()

    @app.post("/v1/query/stream")
    async def query_stream(
        body: QueryRequest,
        ctx: AppContext = Depends(get_context),
        _access: None = Depends(api_access),
    ) -> StreamingResponse:
        span = ctx.tracer.start("POST /v1/query/stream", model=ctx.settings.llm_model)
        filters = Filters(
            region=body.filters.region,
            portal=body.filters.portal,
            trade_bucket=body.filters.trade_bucket,
            source_type=body.filters.source_type,
            open_only=body.filters.open_only,
        )
        retrieval_started = time.perf_counter()
        try:
            outcome = await ctx.retriever.retrieve(
                body.query,
                filters=filters,
                top_k_retrieve=body.top_k_retrieve,
                top_k_final=body.top_k_final,
                use_rerank=body.use_rerank,
            )
        except StoreUnavailable as exc:
            span.status = "error"
            span.finish()
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except EmbeddingError as exc:
            span.status = "error"
            span.finish()
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            span.status = "error"
            span.finish()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        span.retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000.0, 3)
        llm_started = time.perf_counter()

        async def generator() -> AsyncIterator[str]:
            try:
                async for event in stream_answer(
                    query=body.query,
                    chunks=outcome.chunks,
                    llm=ctx.llm,
                    retrieval_debug=outcome.debug,
                    model_name=ctx.settings.llm_model,
                ):
                    if event["event"] == "done":
                        data = event["data"]
                        usage = data.get("usage") or {}
                        span.record_usage(
                            int(usage.get("prompt_tokens", 0)),
                            int(usage.get("completion_tokens", 0)),
                            str(usage.get("model", "")),
                        )
                        span.citation_count = len(data.get("citations") or [])
                        span.status = str(data.get("status") or "answered")
                    yield sse(event["event"], event["data"])
            except Exception:  # the response already started, so report in band
                span.status = "error"
                logger.exception("streaming answer failed")
                yield sse("error", {"message": "internal error while streaming the answer"})
            finally:
                span.llm_ms = round((time.perf_counter() - llm_started) * 1000.0, 3)
                span.finish()

        return StreamingResponse(
            generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/agent/qualify", response_model=QualificationResponse)
    async def qualify(
        body: QualificationRequest,
        ctx: AppContext = Depends(get_context),
        _access: None = Depends(api_access),
    ) -> QualificationResponse:
        span = ctx.tracer.start("POST /v1/agent/qualify", model=ctx.settings.llm_model)
        try:
            response = await ctx.agent.run(body.question, body.contractor_profile)
        except LLMError as exc:
            span.status = "error"
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        else:
            # Tool latency is retrieval and storage work; everything else in the
            # request is model time, which Span fills in at finish.
            span.retrieval_ms = round(
                sum(entry.latency_ms for entry in response.tool_trace), 3
            )
            span.record_usage(
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                response.usage.model,
            )
            span.citation_count = len(response.citations)
            span.tool_calls = response.usage.tool_calls
            span.status = response.status
            return response
        finally:
            span.finish()

    return app


app = create_app()
