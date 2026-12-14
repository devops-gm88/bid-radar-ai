"""Structured request tracing, prompt versioning and cost estimation.

One answered request writes one JSON line to ``TRACE_LOG_PATH`` (default
``.cache/traces.jsonl``, gitignored). The line is self contained so a trace file
can be aggregated with ``jq`` or imported into any log store:

    trace_id, endpoint, prompt_version, model, status, retrieval_ms, llm_ms,
    total_ms, prompt_tokens, completion_tokens, estimated_cost_usd,
    citation_count, tool_calls, cache_hit

Langfuse is optional. When ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY``
are set and the ``langfuse`` package is installed, every span is also sent to
Langfuse as a trace plus one generation. When the package is missing, the keys
are absent or the SDK raises, tracing silently falls back to the JSONL file: an
observability backend must never fail a request.

Pricing lives in ``DEFAULT_PRICING`` as USD per one million tokens. Unknown
models fall back to the ``_default`` entry, which is zero on purpose: reporting
an invented price for an unknown model is worse than reporting no price.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Bumped whenever a system prompt changes. Every trace records the version so a
# quality regression can be tied to a prompt revision.
PROMPT_VERSION = "v1.0"

# USD per one million tokens, input and output.
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "deepseek-chat": {"input": 0.28, "output": 0.42},
    "deepseek-reasoner": {"input": 0.28, "output": 0.42},
    # The gateway reports this alias for the default chat route. Values mirror
    # deepseek-chat; override with LLM_PRICING_JSON when the vendor changes them.
    "deepseek-flash": {"input": 0.28, "output": 0.42},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "_default": {"input": 0.0, "output": 0.0},
}


def pricing_for_model(
    model: str, pricing: Mapping[str, Mapping[str, float]] | None = None
) -> dict[str, float]:
    """Resolve the price entry for a model id, longest prefix wins.

    A gateway may report ``deepseek-chat`` or ``deepseek-chat-0628``, so an
    exact miss falls back to the longest configured prefix. Unknown models use
    the ``_default`` entry.
    """
    table = pricing or DEFAULT_PRICING
    name = (model or "").strip().lower()
    if name in table:
        return dict(table[name])
    candidates = [key for key in table if key != "_default" and name.startswith(key.lower())]
    if candidates:
        return dict(table[max(candidates, key=len)])
    return dict(table.get("_default", {"input": 0.0, "output": 0.0}))


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    model: str,
    pricing: Mapping[str, Mapping[str, float]] | None = None,
) -> float:
    """Estimate request cost in USD from token counts and the price table."""
    rates = pricing_for_model(model, pricing)
    prompt = max(0, int(prompt_tokens))
    completion = max(0, int(completion_tokens))
    cost = prompt / 1_000_000.0 * float(rates.get("input", 0.0))
    cost += completion / 1_000_000.0 * float(rates.get("output", 0.0))
    return round(cost, 8)


@dataclass
class Span:
    """One in flight request trace, finished exactly once."""

    trace_id: str
    endpoint: str
    prompt_version: str
    model: str
    started_at: float = field(default_factory=time.perf_counter)
    status: str = "ok"
    retrieval_ms: float = 0.0
    llm_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    citation_count: int = 0
    tool_calls: int = 0
    cache_hit: bool = False
    _tracer: Tracer | None = None
    _finished: bool = False

    def record_usage(self, prompt_tokens: int, completion_tokens: int, model: str = "") -> None:
        """Add one completion's token counts, keeping a non empty model id."""
        self.prompt_tokens += max(0, int(prompt_tokens))
        self.completion_tokens += max(0, int(completion_tokens))
        if model and not self.model:
            self.model = model

    def finish(self, status: str | None = None) -> None:
        """Fill derived fields, emit the trace and never raise."""
        if self._finished:
            return
        self._finished = True
        if status:
            self.status = status
        if self._tracer is not None:
            try:
                self._tracer._emit(self)
            except Exception:  # tracing must not break the request
                logger.debug("trace emission failed", exc_info=True)


class Tracer:
    """Writes JSONL traces and optionally mirrors them to Langfuse."""

    def __init__(
        self,
        trace_log_path: Path | str | None = None,
        *,
        pricing: Mapping[str, Mapping[str, float]] | None = None,
        langfuse_public_key: str = "",
        langfuse_secret_key: str = "",
        langfuse_host: str = "",
    ) -> None:
        self._trace_log_path = Path(trace_log_path) if trace_log_path else None
        self._pricing = pricing or DEFAULT_PRICING
        self._lock = threading.Lock()
        self._langfuse_public_key = langfuse_public_key
        self._langfuse_secret_key = langfuse_secret_key
        self._langfuse_host = langfuse_host
        self._langfuse: Any | None = None
        self._langfuse_broken = False
        if self._trace_log_path is not None:
            try:
                self._trace_log_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                logger.warning("cannot create trace directory %s", self._trace_log_path.parent)
                self._trace_log_path = None

    @classmethod
    def from_settings(cls, settings: Any) -> Tracer:
        """Build a tracer from ``app.config.Settings``."""
        return cls(
            settings.trace_log_path,
            pricing=settings.llm_pricing or None,
            langfuse_public_key=settings.langfuse_public_key,
            langfuse_secret_key=settings.langfuse_secret_key,
            langfuse_host=settings.langfuse_host,
        )

    @property
    def trace_log_path(self) -> Path | None:
        return self._trace_log_path

    def start(
        self, endpoint: str, *, model: str = "", prompt_version: str = PROMPT_VERSION
    ) -> Span:
        """Begin one trace. The endpoint string is a short stable label."""
        return Span(
            trace_id=uuid.uuid4().hex,
            endpoint=endpoint,
            prompt_version=prompt_version,
            model=model,
            _tracer=self,
        )

    def _emit(self, span: Span) -> None:
        total_ms = round((time.perf_counter() - span.started_at) * 1000.0, 3)
        llm_ms = span.llm_ms
        if llm_ms is None:
            llm_ms = round(max(0.0, total_ms - span.retrieval_ms), 3)
        cost = estimate_cost_usd(
            span.prompt_tokens, span.completion_tokens, span.model, self._pricing
        )
        record = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "trace_id": span.trace_id,
            "endpoint": span.endpoint,
            "prompt_version": span.prompt_version,
            "model": span.model,
            "status": span.status,
            "retrieval_ms": round(float(span.retrieval_ms), 3),
            "llm_ms": round(float(llm_ms), 3),
            "total_ms": total_ms,
            "prompt_tokens": int(span.prompt_tokens),
            "completion_tokens": int(span.completion_tokens),
            "estimated_cost_usd": cost,
            "citation_count": int(span.citation_count),
            "tool_calls": int(span.tool_calls),
            "cache_hit": bool(span.cache_hit),
        }
        self._write_jsonl(record)
        self._send_langfuse(record)

    def _write_jsonl(self, record: dict[str, Any]) -> None:
        if self._trace_log_path is None:
            return
        try:
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            with self._lock, self._trace_log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            logger.warning("cannot append to trace log %s", self._trace_log_path)

    def _send_langfuse(self, record: dict[str, Any]) -> None:
        if self._langfuse_broken:
            return
        if not (self._langfuse_public_key and self._langfuse_secret_key):
            return
        try:
            client = self._langfuse_client()
            if client is None:
                return
            trace = client.trace(
                id=record["trace_id"],
                name=record["endpoint"],
                metadata={
                    "prompt_version": record["prompt_version"],
                    "status": record["status"],
                    "citation_count": record["citation_count"],
                    "tool_calls": record["tool_calls"],
                },
            )
            trace.generation(
                name="completion",
                model=record["model"],
                usage_details={
                    "input": record["prompt_tokens"],
                    "output": record["completion_tokens"],
                    "total": record["prompt_tokens"] + record["completion_tokens"],
                },
                metadata={"estimated_cost_usd": record["estimated_cost_usd"]},
            )
            client.flush()
        except Exception:
            # Disable after the first failure so a broken backend cannot slow
            # every later request down with repeated timeouts.
            self._langfuse_broken = True
            logger.warning("langfuse export failed, falling back to JSONL traces")

    def _langfuse_client(self) -> Any | None:
        if self._langfuse is not None:
            return self._langfuse
        try:
            from langfuse import Langfuse
        except ImportError:
            logger.info("langfuse is not installed, tracing to JSONL only")
            self._langfuse_broken = True
            return None
        try:
            self._langfuse = Langfuse(
                public_key=self._langfuse_public_key,
                secret_key=self._langfuse_secret_key,
                host=self._langfuse_host or None,
            )
        except Exception:
            self._langfuse_broken = True
            logger.warning("langfuse client could not be created, tracing to JSONL only")
            return None
        return self._langfuse
