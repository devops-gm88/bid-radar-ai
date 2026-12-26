"""Deterministic tests for the pre-IRAP baseline failure logger."""

from __future__ import annotations

import json
from pathlib import Path

from evals.baseline_failure_log import (
    REPORT_JSON,
    REPORT_MARKDOWN,
    TAXONOMY,
    run_baseline_log,
)

PACKET = Path(__file__).resolve().parent / "fixtures" / "baseline_packet"


def test_baseline_log_quantifies_each_taxonomy_failure(tmp_path):
    report = run_baseline_log(PACKET, output_dir=tmp_path)

    assert report["schema_version"] == "1.0"
    assert report["corpus"]["documents"] == 2
    assert report["corpus"]["pages"] == 5
    assert report["corpus"]["chunks"] > 0
    assert set(report["taxonomy"]) == set(TAXONOMY)

    tables = report["taxonomy"]["table_row_column_breakage"]
    assert tables["table_rows"] == 8
    assert tables["broken_rows"] == 1
    assert tables["row_failure_rate"] == 0.125

    conflicts = report["taxonomy"]["addendum_override_collision"]
    assert conflicts["probe_source"] == "manifest"
    assert conflicts["probes"] == 3
    assert conflicts["failed_probes"] == 3
    assert conflicts["failure_rate"] == 1.0

    clauses = report["taxonomy"]["missing_clause_hallucination_or_refusal"]
    assert clauses["probes"] == 4
    assert clauses["failed_probes"] == 2
    assert clauses["failure_rate"] == 0.5

    pages = report["taxonomy"]["scanned_or_empty_page_loss"]
    assert pages["pages"] == 5
    assert pages["empty_pages"] == 1
    assert pages["empty_page_failure_rate"] == 0.2

    citations = report["citation_schema"]
    assert citations["citations_checked"] > 0
    assert citations["citations_valid"] == citations["citations_checked"]
    assert citations["validity_rate"] == 1.0

    stored = json.loads((tmp_path / REPORT_JSON).read_text(encoding="utf-8"))
    assert stored == report

    markdown = (tmp_path / REPORT_MARKDOWN).read_text(encoding="utf-8")
    assert "Pre-IRAP Baseline Failure Log" in markdown
    assert "\u2014" not in markdown
    assert "\u2013" not in markdown
    assert "--" not in markdown


def test_baseline_log_is_byte_reproducible(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    run_baseline_log(PACKET, output_dir=first)
    run_baseline_log(PACKET, output_dir=second)
    for name in (REPORT_JSON, REPORT_MARKDOWN):
        assert (first / name).read_bytes() == (second / name).read_bytes()
