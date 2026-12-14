"""Tool surface for the qualification agent and the read only MCP endpoint.

Three tools are defined here. Two are read only lookups and are the only tools
MCP exposes. The third is a deterministic Python check, so the model never gets
to score a bid by writing prose: it asks for a fit assessment and the numbers
come back from code.

Every failure path returns structured JSON instead of raising. A model that
sends invalid JSON, an unknown document id or an unknown tool gets an error
object in the tool result and can take another step. The loop only stops when
the model stops calling tools or a budget is consumed.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .retrieval import Filters, HybridRetriever

EXCERPT_CHARS = 500
SEARCH_TOP_K = 8
MAX_CHUNKS_PER_RESULT = 200

READ_ONLY_TOOL_NAMES = ("search_tenders", "get_document_chunks")
_READ_ONLY_TOOL_SET = frozenset(READ_ONLY_TOOL_NAMES)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_tenders",
            "description": (
                "Search the indexed Ontario tender corpus with hybrid vector and full text "
                "retrieval, fused with reciprocal rank fusion. Use short keyword phrases or a "
                "natural question. Returns compact chunk summaries with chunk_id, document_id, "
                "bid_number, title, section_label and an excerpt. Always start here when you "
                "need to find candidate tenders. Every chunk id you cite later must come from "
                "a result of this tool or get_document_chunks."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search text, for example 'bid bond requirement Halton paving'.",
                    },
                    "region": {
                        "type": ["string", "null"],
                        "description": "Optional region filter such as 'halton' or 'peel'.",
                    },
                    "portal": {
                        "type": ["string", "null"],
                        "description": "Optional portal filter such as 'Halton Region'.",
                    },
                    "trade_bucket": {
                        "type": ["string", "null"],
                        "description": "Optional trade filter such as 'paving_sitework' or 'electrical'.",
                    },
                    "open_only": {
                        "type": "boolean",
                        "description": "When true, only tenders with a closing date in the future are returned.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document_chunks",
            "description": (
                "Return every chunk of one tender document in reading order. Use this after "
                "search_tenders when you need the full terms, a schedule, or an addendum before "
                "deciding. The document_id must come from a previous tool result."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "The document_id returned by search_tenders.",
                    }
                },
                "required": ["document_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_contractor_fit",
            "description": (
                "Deterministic fit check for one tender against the contractor profile. Returns "
                "region match, trade match, days until closing and an eligible flag computed in "
                "Python. Use this before recommending a bid instead of judging fit yourself."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "bid_number": {
                        "type": "string",
                        "description": "Bid number as it appears in the search result, for example RFQ-26-118.",
                    },
                    "contractor_regions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Regions the contractor works in.",
                    },
                    "contractor_trades": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Trade buckets the contractor is qualified for.",
                    },
                    "min_days_to_close": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Minimum days from now until closing for the bid to be viable.",
                    },
                },
                "required": [
                    "bid_number",
                    "contractor_regions",
                    "contractor_trades",
                ],
            },
        },
    },
]


class SearchTendersArgs(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    region: str | None = None
    portal: str | None = None
    trade_bucket: str | None = None
    open_only: bool = True


class GetDocumentChunksArgs(BaseModel):
    document_id: str = Field(min_length=1, max_length=200)


class CheckContractorFitArgs(BaseModel):
    bid_number: str = Field(min_length=1, max_length=200)
    contractor_regions: list[str] = Field(default_factory=list)
    contractor_trades: list[str] = Field(default_factory=list)
    min_days_to_close: int = Field(default=3, ge=0, le=365)


@dataclass
class ToolExecution:
    """Result of one tool call, including the timing the trace reports."""

    name: str
    arguments: dict[str, Any]
    ok: bool
    result: Any
    latency_ms: float
    raw_arguments: str = ""


@dataclass
class ToolRunner:
    """Executes the agent tool set against one retriever and one store."""

    retriever: HybridRetriever
    store: Any
    excerpt_chars: int = EXCERPT_CHARS
    extra: dict[str, Any] = field(default_factory=dict)

    async def execute(self, name: str, raw_arguments: Any) -> ToolExecution:
        started = time.perf_counter()
        arguments, parse_error = _parse_arguments(raw_arguments)
        raw_text = raw_arguments if isinstance(raw_arguments, str) else json.dumps(
            raw_arguments, default=str
        )
        if parse_error is not None:
            return self._finish(
                name,
                {},
                False,
                _error("invalid_json", parse_error),
                started,
                raw_text,
            )
        handler = {
            "search_tenders": self._search_tenders,
            "get_document_chunks": self._get_document_chunks,
            "check_contractor_fit": self._check_contractor_fit,
        }.get(name)
        if handler is None:
            return self._finish(
                name,
                arguments,
                False,
                _error("unknown_tool", f"no tool named {name!r}"),
                started,
                raw_text,
            )
        try:
            result = await handler(arguments)
        except _ToolFailure as exc:
            return self._finish(
                name, arguments, False, _error(exc.code, exc.message), started, raw_text
            )
        except Exception as exc:  # a tool must never take the loop down
            return self._finish(
                name,
                arguments,
                False,
                _error("tool_failed", _clean_message(exc)),
                started,
                raw_text,
            )
        return self._finish(name, arguments, True, result, started, raw_text)

    def _finish(
        self,
        name: str,
        arguments: dict[str, Any],
        ok: bool,
        result: Any,
        started: float,
        raw_text: str,
    ) -> ToolExecution:
        return ToolExecution(
            name=name,
            arguments=arguments,
            ok=ok,
            result=result,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            raw_arguments=raw_text,
        )

    async def _search_tenders(self, arguments: dict[str, Any]) -> dict[str, Any]:
        args = _validate(SearchTendersArgs, arguments)
        outcome = await self.retriever.retrieve(
            args.query,
            filters=Filters(
                region=args.region,
                portal=args.portal,
                trade_bucket=args.trade_bucket,
                open_only=args.open_only,
            ),
            top_k_retrieve=20,
            top_k_final=SEARCH_TOP_K,
        )
        chunks = outcome.chunks[:MAX_CHUNKS_PER_RESULT]
        return {
            "query": args.query,
            "count": len(chunks),
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "bid_number": chunk.bid_number,
                    "title": chunk.title,
                    "section_label": chunk.section_label,
                    "excerpt": _excerpt(chunk.content, self.excerpt_chars),
                }
                for chunk in chunks
            ],
            "candidate_counts": outcome.debug.get("candidate_counts", {}),
        }

    async def _get_document_chunks(self, arguments: dict[str, Any]) -> dict[str, Any]:
        args = _validate(GetDocumentChunksArgs, arguments)
        rows = await self.store.list_document_chunks(args.document_id)
        if not rows:
            raise _ToolFailure(
                "document_not_found", f"no chunks found for document_id {args.document_id!r}"
            )
        rows = list(rows)[:MAX_CHUNKS_PER_RESULT]
        first = rows[0]
        return {
            "document_id": args.document_id,
            "bid_number": str(first.get("bid_number") or ""),
            "title": str(first.get("title") or ""),
            "count": len(rows),
            "chunks": [
                {
                    "chunk_id": str(row.get("chunk_id") or ""),
                    "chunk_index": int(row.get("chunk_index") or 0),
                    "section_label": str(row.get("section_label") or ""),
                    "content": str(row.get("content") or ""),
                }
                for row in rows
            ],
        }

    async def _check_contractor_fit(self, arguments: dict[str, Any]) -> dict[str, Any]:
        args = _validate(CheckContractorFitArgs, arguments)
        document = await self.store.find_document_by_bid_number(args.bid_number)
        if document is None:
            raise _ToolFailure(
                "bid_not_found", f"no indexed document has bid_number {args.bid_number!r}"
            )
        closing = _as_datetime(document.get("closing_at"))
        now = datetime.now(UTC)
        days_to_close: float | None = None
        if closing is not None:
            if closing.tzinfo is None:
                closing = closing.replace(tzinfo=UTC)
            days_to_close = round((closing - now).total_seconds() / 86400.0, 2)
        regions = {value.strip().lower() for value in args.contractor_regions if value.strip()}
        trades = {value.strip().lower() for value in args.contractor_trades if value.strip()}
        document_region = str(document.get("region") or "").strip().lower()
        document_trade = str(document.get("trade_bucket") or "").strip().lower()
        region_match = not regions or document_region in regions
        trade_match = not trades or document_trade in trades
        meets_min_days = days_to_close is not None and days_to_close >= args.min_days_to_close
        reasons: list[str] = []
        reasons.append(
            f"region {document_region or 'unknown'} matches"
            if region_match
            else f"region {document_region or 'unknown'} is outside the contractor profile"
        )
        reasons.append(
            f"trade {document_trade or 'unknown'} matches"
            if trade_match
            else f"trade {document_trade or 'unknown'} is outside the contractor profile"
        )
        if days_to_close is None:
            reasons.append("closing date is missing, so the deadline cannot be confirmed")
        elif meets_min_days:
            reasons.append(f"closes in {days_to_close} days")
        else:
            reasons.append(
                f"closes in {days_to_close} days, below the minimum of {args.min_days_to_close}"
            )
        return {
            "found": True,
            "bid_number": str(document.get("bid_number") or args.bid_number),
            "document_id": str(document.get("document_id") or ""),
            "title": str(document.get("title") or ""),
            "region": document_region,
            "trade_bucket": document_trade,
            "closing_at": closing.isoformat() if closing is not None else None,
            "days_to_close": days_to_close,
            "min_days_to_close": args.min_days_to_close,
            "region_match": region_match,
            "trade_match": trade_match,
            "meets_min_days": meets_min_days,
            "eligible": bool(region_match and trade_match and meets_min_days),
            "reasons": reasons,
        }


class _ToolFailure(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _validate(model: type[BaseModel], arguments: dict[str, Any]) -> Any:
    try:
        return model.model_validate(arguments)
    except ValidationError as exc:
        details = [
            {"loc": list(error.get("loc", ())), "msg": str(error.get("msg", ""))}
            for error in exc.errors(include_url=False)
        ]
        raise _ToolFailure("invalid_arguments", json.dumps(details, default=str)[:800]) from exc


def _parse_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    if isinstance(raw, dict):
        return raw, None
    if raw is None or raw == "":
        return {}, None
    if not isinstance(raw, str):
        return {}, "tool arguments must be a JSON object"
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return {}, f"tool arguments are not valid JSON: {_clean_message(exc)}"
    if not isinstance(parsed, dict):
        return {}, "tool arguments must decode to a JSON object"
    return parsed, None


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message[:500]}}


def _excerpt(text: str, limit: int) -> str:
    collapsed = re.sub(r"\s+", " ", text or "").strip()
    if len(collapsed) <= limit:
        return collapsed
    cut = collapsed[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return f"{cut} ..."


def _as_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _clean_message(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    text = re.sub(r"(sk-[A-Za-z0-9_\-]{8,})", "sk-***", text)
    return text[:300]


def read_only_tool_definitions() -> list[dict[str, Any]]:
    """The MCP tool list: read only lookups only."""
    return [
        definition
        for definition in TOOL_DEFINITIONS
        if definition["function"]["name"] in _READ_ONLY_TOOL_SET
    ]
