"""Pydantic request and response models for the HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SourceType = Literal["bid_radar", "tender_doc"]


class FiltersModel(BaseModel):
    region: str | None = None
    portal: str | None = None
    trade_bucket: str | None = None
    source_type: SourceType | None = None
    open_only: bool = False


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    filters: FiltersModel = Field(default_factory=FiltersModel)
    top_k_retrieve: int = Field(default=20, ge=1, le=100)
    top_k_final: int = Field(default=5, ge=1, le=50)
    use_rerank: bool = True

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()

    @model_validator(mode="after")
    def final_not_above_retrieve(self) -> QueryRequest:
        if self.top_k_final > self.top_k_retrieve:
            raise ValueError("top_k_final must not exceed top_k_retrieve")
        return self


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    bid_number: str = ""
    title: str = ""
    section_label: str = ""
    quote: str = ""


class CandidateCounts(BaseModel):
    vector: int = 0
    fts: int = 0
    fused: int = 0
    reranked: int = 0
    returned: int = 0


class RetrievalDebug(BaseModel):
    candidate_counts: CandidateCounts = Field(default_factory=CandidateCounts)
    latency_ms: float = 0.0
    rerank_enabled: bool = False
    rrf_k: int = 60
    fts_query: str = ""
    cache_hit: bool = False


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    steps: int = 0
    tool_calls: int = 0


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieval_debug: RetrievalDebug = Field(default_factory=RetrievalDebug)
    usage: Usage = Field(default_factory=Usage)


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    source_type: SourceType = "tender_doc"
    portal: str = ""
    region: str = ""
    trade_bucket: str = ""
    bid_number: str = ""
    closing_at: datetime | None = None
    url: str = ""


class IngestRequest(BaseModel):
    external_key: str = Field(min_length=1, max_length=512)
    title: str = Field(default="", max_length=500)
    text: str = Field(min_length=1)
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)


class IngestResponse(BaseModel):
    document_id: str
    chunks: int
    skipped: bool
    content_sha256: str


class SyncRequest(BaseModel):
    sqlite_path: str | None = None
    limit: int | None = Field(default=None, ge=1, le=100000)


class SyncResponse(BaseModel):
    sqlite_path: str
    scanned: int
    inserted: int
    updated: int
    unchanged: int
    chunks_written: int


class ContractorProfile(BaseModel):
    """The bidder the agent is qualifying tenders for."""

    regions: list[str] = Field(default_factory=list)
    trades: list[str] = Field(default_factory=list)
    min_days_to_close: int = Field(default=3, ge=0, le=365)


class QualificationRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    contractor_profile: ContractorProfile = Field(default_factory=ContractorProfile)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class RecommendedBid(BaseModel):
    bid_number: str
    title: str = ""
    reason: str = ""
    fit: Literal["fit", "not_fit", "unknown"] = "unknown"
    chunk_ids: list[str] = Field(default_factory=list)


class ToolTraceEntry(BaseModel):
    step: int
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    latency_ms: float = 0.0


class QualificationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "answered",
        "insufficient_evidence",
        "max_iterations_reached",
        "budget_exceeded",
    ]
    summary: str = ""
    recommended_bids: list[RecommendedBid] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    tool_trace: list[ToolTraceEntry] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    postgres: str
    pgvector: str
    database: str = ""
    # Redis is reported but never degrades the service: the cache and the rate
    # limiter both fall back locally, so a Redis outage must not fail a probe.
    redis: str = ""
    pool: str = ""
    detail: str = ""


class ErrorResponse(BaseModel):
    detail: str
    debug: dict[str, Any] | None = None
