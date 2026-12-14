"""Offline tests for tracing, prompt versioning and cost estimation.

No network, no Langfuse account and no model download: the tracer is pointed at
tmp_path and the Langfuse path is exercised only through its graceful fallback.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.observability import (
    DEFAULT_PRICING,
    PROMPT_VERSION,
    Span,
    Tracer,
    estimate_cost_usd,
    pricing_for_model,
)
from conftest import make_settings

TRACE_KEYS = [
    "timestamp",
    "trace_id",
    "endpoint",
    "prompt_version",
    "model",
    "status",
    "retrieval_ms",
    "llm_ms",
    "total_ms",
    "prompt_tokens",
    "completion_tokens",
    "estimated_cost_usd",
    "citation_count",
    "tool_calls",
    "cache_hit",
]


def read_traces(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_cost_estimation_uses_the_pricing_table() -> None:
    # 1M input tokens plus 0.5M output tokens at deepseek-chat rates.
    cost = estimate_cost_usd(1_000_000, 500_000, "deepseek-chat")
    assert cost == pytest.approx(0.28 + 0.21)


def test_unknown_models_do_not_get_an_invented_price() -> None:
    assert estimate_cost_usd(2_000_000, 1_000_000, "some-local-model") == 0.0


def test_pricing_matches_the_longest_model_prefix() -> None:
    rates = pricing_for_model("deepseek-chat-0628")
    assert rates == DEFAULT_PRICING["deepseek-chat"]


def test_custom_pricing_overrides_the_defaults(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "traces.jsonl", pricing={"test-model": {"input": 1.0, "output": 2.0}})
    span = tracer.start("test", model="test-model")
    span.record_usage(1_000_000, 1_000_000)
    span.finish()

    record = read_traces(tmp_path / "traces.jsonl")[0]
    assert record["estimated_cost_usd"] == pytest.approx(3.0)


def test_one_finished_span_writes_one_complete_json_line(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "nested" / "traces.jsonl")
    span = tracer.start("POST /v1/query", model="deepseek-chat")
    span.retrieval_ms = 12.5
    span.llm_ms = 340.0
    span.record_usage(1000, 200, "deepseek-chat")
    span.citation_count = 3
    span.finish("answered")

    lines = read_traces(tmp_path / "nested" / "traces.jsonl")
    assert len(lines) == 1
    record = lines[0]
    assert list(record) == TRACE_KEYS
    assert record["endpoint"] == "POST /v1/query"
    assert record["prompt_version"] == PROMPT_VERSION
    assert record["model"] == "deepseek-chat"
    assert record["status"] == "answered"
    assert record["retrieval_ms"] == 12.5
    assert record["llm_ms"] == 340.0
    assert record["prompt_tokens"] == 1000
    assert record["completion_tokens"] == 200
    assert record["citation_count"] == 3
    assert record["total_ms"] >= 0.0
    assert record["estimated_cost_usd"] == pytest.approx(0.00028 + 0.000084)
    assert len(record["trace_id"]) == 32


def test_finishing_twice_still_writes_one_line(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "traces.jsonl")
    span = tracer.start("test")
    span.finish("answered")
    span.finish("error")
    assert len(read_traces(tmp_path / "traces.jsonl")) == 1


def test_llm_ms_is_derived_when_the_caller_leaves_it_unset(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "traces.jsonl")
    span = tracer.start("POST /v1/agent/qualify")
    span.retrieval_ms = 40.0
    span.finish("answered")
    record = read_traces(tmp_path / "traces.jsonl")[0]
    assert record["llm_ms"] == pytest.approx(max(0.0, record["total_ms"] - 40.0), abs=0.01)


def test_langfuse_without_the_package_falls_back_to_jsonl(tmp_path: Path) -> None:
    tracer = Tracer(
        tmp_path / "traces.jsonl",
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
    )
    span = tracer.start("POST /v1/query", model="deepseek-chat")
    span.finish("answered")
    assert len(read_traces(tmp_path / "traces.jsonl")) == 1


def test_an_unwritable_trace_path_does_not_break_the_request(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    tracer = Tracer(blocker / "traces.jsonl")
    assert tracer.trace_log_path is None
    span = tracer.start("POST /v1/query")
    span.finish("answered")  # must not raise


def test_query_endpoint_emits_a_trace(tmp_path: Path, client_factory, corpus_store) -> None:
    trace_path = tmp_path / "traces.jsonl"
    client = client_factory(
        store=corpus_store, settings=make_settings(trace_log_path=trace_path)
    )

    response = client.post("/v1/query", json={"query": "bid bond RFQ-26-118"})
    assert response.status_code == 200, response.text

    record = read_traces(trace_path)[0]
    assert record["endpoint"] == "POST /v1/query"
    assert record["status"] == "answered"
    assert record["model"] == "fake-chat-v1"
    assert record["prompt_tokens"] == 321
    assert record["completion_tokens"] == 45
    assert record["citation_count"] == 1
    assert record["llm_ms"] >= 0.0


def test_stream_endpoint_emits_a_trace(tmp_path: Path, client_factory, corpus_store) -> None:
    trace_path = tmp_path / "traces.jsonl"
    client = client_factory(
        store=corpus_store, settings=make_settings(trace_log_path=trace_path)
    )

    response = client.post("/v1/query/stream", json={"query": "bid bond RFQ-26-118"})
    assert response.status_code == 200, response.text
    assert "event: done" in response.text

    record = read_traces(trace_path)[0]
    assert record["endpoint"] == "POST /v1/query/stream"
    assert record["status"] == "answered"
    assert record["prompt_tokens"] == 210


def test_agent_endpoint_emits_a_trace_with_tool_counts(
    tmp_path: Path, client_factory, corpus_store
) -> None:
    from test_agent import ScriptedToolLLM, first_sentence, make_call, make_turn

    def final_turn(messages):
        payload = json.loads(messages[-1]["content"])
        chunk = payload["chunks"][0]
        return make_turn(
            content=json.dumps(
                {
                    "status": "answered",
                    "summary": "RFQ-26-118 is a Halton watermain tender with a bid bond.",
                    "recommended_bids": [{"bid_number": "RFQ-26-118", "fit": "fit"}],
                    "citations": [
                        {
                            "chunk_id": chunk["chunk_id"],
                            "quote": first_sentence(chunk["excerpt"]),
                        }
                    ],
                }
            )
        )

    trace_path = tmp_path / "traces.jsonl"
    model = ScriptedToolLLM(
        [
            lambda messages: make_turn(
                make_call("search_tenders", {"query": "watermain", "open_only": False})
            ),
            final_turn,
        ]
    )
    client = client_factory(
        store=corpus_store,
        settings=make_settings(trace_log_path=trace_path),
        agent_model=model,
    )

    response = client.post(
        "/v1/agent/qualify",
        json={
            "question": "Which Halton watermain can we bid?",
            "contractor_profile": {"regions": ["halton"], "trades": ["paving_sitework"]},
        },
    )
    assert response.status_code == 200, response.text

    record = read_traces(trace_path)[0]
    assert record["endpoint"] == "POST /v1/agent/qualify"
    assert record["tool_calls"] == 1
    assert record["prompt_tokens"] == 200
    assert record["retrieval_ms"] >= 0.0


def test_span_defaults_to_the_shared_prompt_version(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "traces.jsonl")
    span: Span = tracer.start("test")
    assert span.prompt_version == PROMPT_VERSION
    span.finish()
