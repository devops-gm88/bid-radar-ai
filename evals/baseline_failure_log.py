"""Unmodified plain text baseline failure logger.

This tool is an empirical evidence collector for the pre-IRAP text only
baseline. It reads local plain text tender dumps, runs the existing chunker and
the existing retrieval pipeline with the deterministic offline embedder, and
validates citations with the existing schema. It writes a deterministic JSON and
Markdown report. It has no PDF parser, no OCR, no model call and no compliance
decision logic.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.chunker import Chunk, chunk_document, classify_heading
from app.config import PROJECT_ROOT
from app.embeddings import DeterministicHashEmbedder
from app.retrieval import STOPWORDS, HybridRetriever
from app.schemas import Citation

SCHEMA_VERSION = "1.0"
REPORT_JSON = "baseline_failure_report.json"
REPORT_MARKDOWN = "baseline_failure_report.md"
DOCUMENT_SUFFIXES = {".txt", ".md"}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
PAGE_MARKER_LINE = re.compile(
    r"(?m)^[ \t]*Page[ \t]+\d+(?:[ \t]+of[ \t]+\d+)?[ \t]*$",
    re.IGNORECASE,
)
CROSS_REFERENCE = re.compile(
    r"\b(?:refer to|see section|as per section|governed by|set out in|"
    r"in accordance with|section\s+\d)\b",
    re.IGNORECASE,
)
DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{4}|"
    r"(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
CSI_PATTERN = re.compile(
    r"\b(?:Section|CSI|Division)\s+\d{2}\s*\d{2}\s*\d{2}(?:\s+\d{2})?\b",
    re.IGNORECASE,
)
TABLE_SECTION_HINTS = (
    "schedule of quantities",
    "schedule of prices",
    "price schedule",
    "bill of quantities",
    "unit price",
    "schedule of items",
)
TAXONOMY = (
    "table_row_column_breakage",
    "addendum_override_collision",
    "missing_clause_hallucination_or_refusal",
    "scanned_or_empty_page_loss",
)
DEFAULT_CLAUSE_PROBES = (
    {
        "id": "bonding",
        "query": "bid bond bid security requirement",
        "terms": ["bid bond", "bid security", "bonding", "surety"],
    },
    {
        "id": "wsib",
        "query": "WSIB Workplace Safety and Insurance Board clearance",
        "terms": ["wsib", "workplace safety and insurance"],
    },
    {
        "id": "cgl",
        "query": "commercial general liability insurance CGL coverage",
        "terms": ["cgl", "commercial general liability", "general liability"],
    },
    {
        "id": "construction_act_holdback",
        "query": "Construction Act holdback lien",
        "terms": ["construction act", "holdback", "lien"],
    },
)


@dataclass
class PacketDocument:
    doc_id: str
    filename: str
    text: str
    chunks: list[Chunk]


class BaselineStore:
    """In-memory search surface that mirrors the Postgres store contract."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records

    def _matches(self, record: dict[str, Any], filters: Any) -> bool:
        if filters.region and record.get("region") != filters.region:
            return False
        if filters.portal and record.get("portal") != filters.portal:
            return False
        if filters.trade_bucket and record.get("trade_bucket") != filters.trade_bucket:
            return False
        if filters.source_type and record.get("source_type") != filters.source_type:
            return False
        if filters.open_only:
            return False
        return True

    async def search(self, plan: Any) -> list[dict[str, Any]]:
        rows = [row for row in self._records if self._matches(row, plan.filters)]
        scored: list[tuple[float, dict[str, Any]]] = []
        if plan.kind == "vector":
            query_vector = [
                float(value) for value in json.loads(plan.params[0])
            ]
            for row in rows:
                score = sum(
                    a * b for a, b in zip(query_vector, row["embedding"], strict=True)
                )
                scored.append((score, row))
        else:
            query = str(plan.params[0])
            query_tokens = {
                token
                for token in TOKEN_PATTERN.findall(query.lower())
                if token not in STOPWORDS
            }
            for row in rows:
                content_tokens = set(
                    TOKEN_PATTERN.findall(
                        (row["content"] + " " + row["section_label"]).lower()
                    )
                )
                overlap = sum(
                    1 for token in query_tokens if token in content_tokens
                )
                if overlap:
                    scored.append(
                        (overlap / (len(query_tokens) ** 0.5), row)
                    )
        scored.sort(key=lambda item: (-item[0], item[1]["chunk_id"]))
        return [
            {key: value for key, value in row.items() if key != "embedding"}
            for _, row in scored[: plan.limit]
        ]


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def _load_manifest(
    input_dir: Path, manifest_path: Path | None
) -> tuple[dict[str, Any], Path | None]:
    if manifest_path is not None:
        path = Path(manifest_path)
        if not path.is_file():
            raise FileNotFoundError(f"manifest not found: {path}")
    else:
        candidate = input_dir / "manifest.json"
        path = candidate if candidate.is_file() else None
    if path is None:
        return {}, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest must be a JSON object")
    return payload, path


def _load_documents(input_dir: Path, chunk_size: int, chunk_overlap: int) -> list[PacketDocument]:
    paths = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in DOCUMENT_SUFFIXES
    )
    if not paths:
        raise ValueError(
            f"no plain text documents with suffix {sorted(DOCUMENT_SUFFIXES)} in {input_dir}"
        )
    documents: list[PacketDocument] = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks = chunk_document(
            text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        documents.append(
            PacketDocument(
                doc_id=path.stem,
                filename=path.name,
                text=text,
                chunks=chunks,
            )
        )
    return documents


def _chunk_records(documents: list[PacketDocument]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for document in documents:
        for chunk in document.chunks:
            records.append(
                {
                    "chunk_id": f"{document.doc_id}:{chunk.chunk_index}",
                    "document_id": document.doc_id,
                    "content": chunk.content,
                    "section_label": chunk.section_label,
                    "chunk_index": chunk.chunk_index,
                    "title": document.filename,
                    "bid_number": "",
                    "portal": "",
                    "source_type": "",
                    "region": "",
                    "trade_bucket": "",
                    "closing_at": None,
                }
            )
    return records


def _split_pages(text: str) -> list[str]:
    if "\f" in text:
        parts = text.split("\f")
        if parts and not parts[-1].strip():
            parts.pop()
        return parts or [text]
    matches = list(PAGE_MARKER_LINE.finditer(text))
    if not matches:
        return [text]
    parts: list[str] = []
    start = 0
    for match in matches:
        parts.append(text[start : match.start()])
        start = match.end()
    parts.append(text[start:])
    if parts and not parts[-1].strip():
        parts.pop()
    return parts or [text]


def _evaluate_empty_pages(
    documents: list[PacketDocument], empty_page_chars: int
) -> dict[str, Any]:
    total_pages = 0
    empty_pages = 0
    documents_with_empty_pages = 0
    affected_documents = 0
    evidence: list[dict[str, Any]] = []
    for document in documents:
        pages = _split_pages(document.text)
        empty_numbers = [
            index + 1
            for index, page in enumerate(pages)
            if len(re.sub(r"\s+", "", page)) < empty_page_chars
        ]
        total_pages += len(pages)
        empty_pages += len(empty_numbers)
        if empty_numbers:
            affected_documents += 1
        documents_with_empty_pages += 1
        if empty_numbers:
            evidence.append(
                {
                    "document_id": document.doc_id,
                    "filename": document.filename,
                    "pages": len(pages),
                    "empty_pages": len(empty_numbers),
                    "empty_page_numbers": empty_numbers,
                    "chunks": len(document.chunks),
                }
            )
    return {
        "definition": (
            "Pages with near-zero extracted text that the plain text pipeline "
            "cannot represent."
        ),
        "char_threshold": empty_page_chars,
        "pages": total_pages,
        "empty_pages": empty_pages,
        "empty_page_failure_rate": _rate(empty_pages, total_pages),
        "documents": documents_with_empty_pages,
        "documents_affected": affected_documents,
        "document_failure_rate": _rate(affected_documents, documents_with_empty_pages),
        "evidence": evidence,
    }


def _table_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    section = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading = classify_heading(line)
        if heading is not None:
            section = heading
            continue
        in_table_section = any(hint in section.lower() for hint in TABLE_SECTION_HINTS)
        if "|" in line:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells) < 2:
                continue
            if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell):
                continue
            if not any(re.search(r"\d", cell) for cell in cells):
                continue
            rows.append({"line": line, "cells": cells, "pipe": True})
            continue
        if not in_table_section:
            continue
        cells = [cell.strip() for cell in re.split(r"\s{2,}|\t", line) if cell.strip()]
        if len(cells) < 2 or not any(re.search(r"\d", cell) for cell in cells):
            continue
        rows.append({"line": line, "cells": cells, "pipe": False})
    return rows


def _evaluate_tables(documents: list[PacketDocument]) -> dict[str, Any]:
    total_rows = 0
    broken_rows = 0
    documents_with_tables = 0
    affected_documents = 0
    evidence: list[dict[str, Any]] = []
    for document in documents:
        rows = _table_rows(document.text)
        if not rows:
            continue
        documents_with_tables += 1
        chunk_texts = [_normalize_space(chunk.content) for chunk in document.chunks]
        pipe_rows = [row for row in rows if row["pipe"]]
        expected_cells = None
        if pipe_rows:
            expected_cells = Counter(
                len(row["cells"]) for row in pipe_rows
            ).most_common(1)[0][0]
        broken: list[dict[str, Any]] = []
        for row in rows:
            normalized = _normalize_space(row["line"])
            split_across_chunks = not any(
                normalized in chunk_text for chunk_text in chunk_texts
            )
            misaligned = (
                row["pipe"]
                and expected_cells is not None
                and len(row["cells"]) != expected_cells
            )
            reasons = []
            if split_across_chunks:
                reasons.append("split_across_chunks")
            if misaligned:
                reasons.append("inconsistent_column_count")
            if reasons:
                broken.append(
                    {
                        "row": normalized[:200],
                        "reasons": reasons,
                        "cells": len(row["cells"]),
                    }
                )
        total_rows += len(rows)
        broken_rows += len(broken)
        if broken:
            affected_documents += 1
            evidence.append(
                {
                    "document_id": document.doc_id,
                    "filename": document.filename,
                    "table_rows": len(rows),
                    "broken_rows": len(broken),
                    "examples": broken[:3],
                }
            )
    return {
        "definition": (
            "Table rows from Schedule of Quantities or unit price sections that "
            "are split across chunk boundaries or have inconsistent column counts."
        ),
        "documents_with_tables": documents_with_tables,
        "documents_affected": affected_documents,
        "document_failure_rate": _rate(affected_documents, documents_with_tables),
        "table_rows": total_rows,
        "broken_rows": broken_rows,
        "row_failure_rate": _rate(broken_rows, total_rows),
        "evidence": evidence,
    }


def _alias_map(documents: list[PacketDocument]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for document in documents:
        aliases[document.doc_id] = document.doc_id
        aliases[document.filename] = document.doc_id
        aliases[Path(document.filename).name] = document.doc_id
    return aliases


def _resolve_document(
    name: str, aliases: dict[str, str], context: str
) -> str:
    resolved = aliases.get(name)
    if resolved is None:
        raise ValueError(f"unknown document {name!r} in {context}")
    return resolved


def _unique_terms(pattern: re.Pattern[str], text: str) -> set[str]:
    return {
        _normalize_space(match.group(0))
        for match in pattern.finditer(text)
    }


def _auto_conflict_probes(
    documents: list[PacketDocument],
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    by_filename = {document.filename: document for document in documents}
    by_doc_id = {document.doc_id: document for document in documents}
    pairs: list[tuple[PacketDocument, PacketDocument]] = []
    manifest_pairs = manifest.get("addendum_pairs")
    if isinstance(manifest_pairs, list):
        for pair in manifest_pairs:
            if not isinstance(pair, dict):
                continue
            base_name = str(pair.get("base") or "")
            addendum_name = str(pair.get("addendum") or "")
            base = by_filename.get(base_name) or by_doc_id.get(base_name)
            addendum = by_filename.get(addendum_name) or by_doc_id.get(addendum_name)
            if base is not None and addendum is not None:
                pairs.append((base, addendum))
    else:
        for document in documents:
            match = re.match(
                r"^(.*?)[-_ ]+addendum[-_ ]*\d+$", document.doc_id, re.IGNORECASE
            )
            if match is None:
                continue
            base = by_filename.get(match.group(1) + ".txt") or by_doc_id.get(
                match.group(1)
            )
            if base is not None:
                pairs.append((base, document))

    probes: list[dict[str, Any]] = []
    fields = (
        ("closing_date", "closing date submission deadline addendum", DATE_PATTERN),
        ("csi_clause", "CSI section specification clause", CSI_PATTERN),
    )
    for base, addendum in pairs:
        for field_name, query, pattern in fields:
            base_values = _unique_terms(pattern, base.text)
            addendum_values = _unique_terms(pattern, addendum.text)
            base_only = sorted(base_values - addendum_values)
            addendum_only = sorted(addendum_values - base_values)
            if not base_only or not addendum_only:
                continue
            probes.append(
                {
                    "id": f"auto-{base.doc_id}-{field_name}",
                    "query": query,
                    "conflict_terms": [
                        {"document": base.filename, "terms": base_only},
                        {"document": addendum.filename, "terms": addendum_only},
                    ],
                }
            )
    return probes


def _evaluate_conflicts(
    documents: list[PacketDocument],
    manifest: dict[str, Any],
    retrieve: Any,
    top_k: int,
) -> dict[str, Any]:
    probes = manifest.get("conflict_probes")
    source = "manifest"
    if not isinstance(probes, list) or not probes:
        probes = _auto_conflict_probes(documents, manifest)
        source = "auto" if probes else "none"
    aliases = _alias_map(documents)
    failed = 0
    evidence: list[dict[str, Any]] = []
    for raw_probe in probes:
        if not isinstance(raw_probe, dict):
            raise ValueError("conflict probe must be an object")
        query = str(raw_probe.get("query") or "").strip()
        if not query:
            raise ValueError("conflict probe needs a query")
        groups: list[dict[str, Any]] = []
        for raw_group in raw_probe.get("conflict_terms") or []:
            if not isinstance(raw_group, dict):
                raise ValueError("conflict_terms entry must be an object")
            doc_id = _resolve_document(
                str(raw_group.get("document") or ""), aliases, "conflict probe"
            )
            terms = [str(term) for term in raw_group.get("terms") or [] if str(term)]
            groups.append({"document_id": doc_id, "terms": terms})
        if len(groups) < 2:
            raise ValueError("conflict probe needs at least two conflict term groups")
        hits = retrieve(query, top_k).chunks
        matched_groups: list[dict[str, Any]] = []
        for group in groups:
            matched_hits = []
            for hit in hits:
                if hit.document_id != group["document_id"]:
                    continue
                lowered = hit.content.lower()
                if any(term.lower() in lowered for term in group["terms"]):
                    matched_hits.append(
                        {
                            "chunk_id": hit.chunk_id,
                            "section_label": hit.section_label,
                        }
                    )
            matched_groups.append(
                {
                    "document_id": group["document_id"],
                    "terms": group["terms"],
                    "matched": bool(matched_hits),
                    "hits": matched_hits,
                }
            )
        collision = len(matched_groups) >= 2 and all(
            group["matched"] for group in matched_groups
        )
        if collision:
            failed += 1
        evidence.append(
            {
                "probe_id": str(raw_probe.get("id") or query[:40]),
                "query": query,
                "failed": collision,
                "conflict_groups": matched_groups,
                "top_k": [
                    {
                        "chunk_id": hit.chunk_id,
                        "document_id": hit.document_id,
                        "section_label": hit.section_label,
                    }
                    for hit in hits
                ],
            }
        )
    return {
        "definition": (
            "Configured base and addendum conflicting values that are returned "
            "together in the top retrieval window without temporal precedence."
        ),
        "probe_source": source,
        "probes": len(probes),
        "failed_probes": failed,
        "failure_rate": _rate(failed, len(probes)),
        "evidence": evidence,
    }


def _evaluate_clauses(
    documents: list[PacketDocument],
    manifest: dict[str, Any],
    retrieve: Any,
    top_k: int,
) -> dict[str, Any]:
    probes = manifest.get("clause_probes")
    if not isinstance(probes, list) or not probes:
        probes = [dict(probe) for probe in DEFAULT_CLAUSE_PROBES]
    corpus_lower = "\n".join(document.text.lower() for document in documents)
    failed = 0
    evidence: list[dict[str, Any]] = []
    for raw_probe in probes:
        if not isinstance(raw_probe, dict):
            raise ValueError("clause probe must be an object")
        query = str(raw_probe.get("query") or "").strip()
        terms = [str(term) for term in raw_probe.get("terms") or [] if str(term)]
        if not query or not terms:
            raise ValueError("clause probe needs a query and terms")
        expected = raw_probe.get("expected")
        if expected not in {"present", "absent"}:
            expected = (
                "present"
                if any(term.lower() in corpus_lower for term in terms)
                else "absent"
            )
        hits = retrieve(query, top_k).chunks
        supporting = [
            hit
            for hit in hits
            if any(
                term.lower() in (hit.content + " " + hit.section_label).lower()
                for term in terms
            )
        ]
        evidence_found = bool(supporting)
        if expected == "present":
            failure = not evidence_found
        else:
            failure = evidence_found
        if failure:
            failed += 1
        cross_reference_only = evidence_found and all(
            CROSS_REFERENCE.search(hit.content) for hit in supporting
        )
        evidence.append(
            {
                "probe_id": str(raw_probe.get("id") or query[:40]),
                "query": query,
                "expected": expected,
                "evidence_found": evidence_found,
                "cross_reference_only": cross_reference_only,
                "failed": failure,
                "supporting_chunks": [
                    {
                        "chunk_id": hit.chunk_id,
                        "document_id": hit.document_id,
                        "section_label": hit.section_label,
                    }
                    for hit in supporting
                ],
                "top_k": [
                    {
                        "chunk_id": hit.chunk_id,
                        "document_id": hit.document_id,
                        "section_label": hit.section_label,
                    }
                    for hit in hits
                ],
            }
        )
    return {
        "definition": (
            "Required bonding, WSIB, CGL or Construction Act holdback clauses "
            "that are absent, cross-referenced only, or not retrieved."
        ),
        "probes": len(probes),
        "failed_probes": failed,
        "failure_rate": _rate(failed, len(probes)),
        "evidence": evidence,
    }


def _citation_check(
    outcomes: list[tuple[str, Any]], chunk_ids: set[str]
) -> dict[str, Any]:
    checked = 0
    valid = 0
    failures: list[dict[str, Any]] = []
    for probe_id, outcome in outcomes:
        for hit in outcome.chunks:
            checked += 1
            try:
                citation = Citation(
                    chunk_id=hit.chunk_id,
                    document_id=hit.document_id,
                    title=hit.title,
                    section_label=hit.section_label,
                    quote=hit.content[:240],
                )
                payload = citation.model_dump()
                ok = (
                    bool(payload["chunk_id"])
                    and bool(payload["document_id"])
                    and payload["chunk_id"] in chunk_ids
                    and payload["chunk_id"] == hit.chunk_id
                )
            except Exception as exc:
                ok = False
                failures.append(
                    {
                        "probe_id": probe_id,
                        "chunk_id": hit.chunk_id,
                        "error": type(exc).__name__,
                    }
                )
                continue
            if ok:
                valid += 1
            else:
                failures.append(
                    {
                        "probe_id": probe_id,
                        "chunk_id": hit.chunk_id,
                        "error": "citation_not_grounded_in_chunk_index",
                    }
                )
    return {
        "retrieval_probes": len(outcomes),
        "citations_checked": checked,
        "citations_valid": valid,
        "validity_rate": _rate(valid, checked),
        "invalid_citations": failures[:10],
    }


def _render_markdown(report: dict[str, Any]) -> str:
    config = report["configuration"]
    corpus = report["corpus"]
    taxonomy = report["taxonomy"]
    lines = [
        "# Pre-IRAP Baseline Failure Log",
        "",
        "Generated by `evals/baseline_failure_log.py`. This is a deterministic "
        "observation of the unmodified plain text baseline, not a compliance "
        "decision.",
        "",
        f"Input packet: `{report['input_name']}`",
        f"Manifest: `{report['manifest'] or 'none'}`",
        (
            f"Chunking: chunk_size={config['chunk_size']}, "
            f"chunk_overlap={config['chunk_overlap']}"
        ),
        (
            f"Retrieval: top_k={config['top_k']}, deterministic hash embeddings, "
            "rerank disabled"
        ),
        (
            f"Corpus: {corpus['documents']} documents, {corpus['pages']} pages, "
            f"{corpus['chunks']} chunks"
        ),
        "",
        "## Taxonomy Failure Rates",
        "",
        "### table_row_column_breakage",
        f"- Definition: {taxonomy['table_row_column_breakage']['definition']}",
        (
            "- Documents affected: "
            f"{taxonomy['table_row_column_breakage']['documents_affected']} of "
            f"{taxonomy['table_row_column_breakage']['documents_with_tables']} "
            f"(rate {_format_rate(taxonomy['table_row_column_breakage']['document_failure_rate'])})"
        ),
        (
            "- Broken table rows: "
            f"{taxonomy['table_row_column_breakage']['broken_rows']} of "
            f"{taxonomy['table_row_column_breakage']['table_rows']} "
            f"(rate {_format_rate(taxonomy['table_row_column_breakage']['row_failure_rate'])})"
        ),
        "",
        "### addendum_override_collision",
        f"- Definition: {taxonomy['addendum_override_collision']['definition']}",
        f"- Probe source: {taxonomy['addendum_override_collision']['probe_source']}",
        (
            "- Failed probes: "
            f"{taxonomy['addendum_override_collision']['failed_probes']} of "
            f"{taxonomy['addendum_override_collision']['probes']} "
            f"(rate {_format_rate(taxonomy['addendum_override_collision']['failure_rate'])})"
        ),
        "",
        "### missing_clause_hallucination_or_refusal",
        f"- Definition: {taxonomy['missing_clause_hallucination_or_refusal']['definition']}",
        (
            "- Failed probes: "
            f"{taxonomy['missing_clause_hallucination_or_refusal']['failed_probes']} of "
            f"{taxonomy['missing_clause_hallucination_or_refusal']['probes']} "
            f"(rate {_format_rate(taxonomy['missing_clause_hallucination_or_refusal']['failure_rate'])})"
        ),
        "",
        "### scanned_or_empty_page_loss",
        f"- Definition: {taxonomy['scanned_or_empty_page_loss']['definition']}",
        (
            "- Empty pages: "
            f"{taxonomy['scanned_or_empty_page_loss']['empty_pages']} of "
            f"{taxonomy['scanned_or_empty_page_loss']['pages']} "
            f"(rate {_format_rate(taxonomy['scanned_or_empty_page_loss']['empty_page_failure_rate'])})"
        ),
        (
            "- Documents affected: "
            f"{taxonomy['scanned_or_empty_page_loss']['documents_affected']} of "
            f"{taxonomy['scanned_or_empty_page_loss']['documents']} "
            f"(rate {_format_rate(taxonomy['scanned_or_empty_page_loss']['document_failure_rate'])})"
        ),
        "",
        "## Citation Schema Check",
        (
            f"- Citations checked: {report['citation_schema']['citations_checked']}, "
            f"valid: {report['citation_schema']['citations_valid']}, "
            f"rate: {_format_rate(report['citation_schema']['validity_rate'])}"
        ),
        "",
        "## Notes",
        "- The JSON report keeps the per probe and per document evidence.",
        "- Private packets should write output under the gitignored `evals/out/`.",
        "",
    ]
    return "\n".join(lines)


def _format_rate(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.4f}"


def _write_reports(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / REPORT_JSON
    markdown_path = output_dir / REPORT_MARKDOWN
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def run_baseline_log(
    input_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    top_k: int = 5,
    empty_page_chars: int = 32,
) -> dict[str, Any]:
    input_path = Path(input_dir)
    if not input_path.is_dir():
        raise ValueError(f"input directory not found: {input_path}")
    manifest, resolved_manifest = _load_manifest(
        input_path, Path(manifest_path) if manifest_path is not None else None
    )
    documents = _load_documents(input_path, chunk_size, chunk_overlap)
    records = _chunk_records(documents)
    embedder = DeterministicHashEmbedder()
    if records:
        vectors = embedder.embed_documents(
            [str(record["content"]) for record in records]
        )
        for record, vector in zip(records, vectors, strict=True):
            record["embedding"] = vector
    store = BaselineStore(records)
    retriever = HybridRetriever(
        store,
        embedder,
        reranker=None,
        rrf_k=60,
        rerank_enabled=False,
    )

    retrieved: list[Any] = []

    def retrieve(query: str, limit: int) -> Any:
        outcome = asyncio.run(
            retriever.retrieve(
                query,
                top_k_retrieve=max(1, limit),
                top_k_final=max(1, limit),
                use_rerank=False,
            )
        )
        retrieved.append(outcome)
        return outcome

    conflict = _evaluate_conflicts(documents, manifest, retrieve, top_k)
    clauses = _evaluate_clauses(documents, manifest, retrieve, top_k)
    tables = _evaluate_tables(documents)
    pages = _evaluate_empty_pages(documents, empty_page_chars)
    chunk_ids = {str(record["chunk_id"]) for record in records}
    citation_schema = _citation_check(
        [(str(index + 1), outcome) for index, outcome in enumerate(retrieved)],
        chunk_ids,
    )
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "baseline_failure_log",
        "input_name": input_path.name,
        "manifest": resolved_manifest.name if resolved_manifest else None,
        "configuration": {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "top_k": top_k,
            "empty_page_char_threshold": empty_page_chars,
            "embedding_provider": "deterministic",
            "rerank_enabled": False,
        },
        "corpus": {
            "documents": len(documents),
            "pages": pages["pages"],
            "chunks": len(records),
            "empty_pages": pages["empty_pages"],
            "empty_page_rate": _rate(pages["empty_pages"], pages["pages"]),
        },
        "taxonomy": {
            "table_row_column_breakage": tables,
            "addendum_override_collision": conflict,
            "missing_clause_hallucination_or_refusal": clauses,
            "scanned_or_empty_page_loss": pages,
        },
        "citation_schema": citation_schema,
    }
    if output_dir is None:
        run_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", input_path.name).strip("._")
        output_path = PROJECT_ROOT / "evals" / "out" / (run_name or "baseline")
    else:
        output_path = Path(output_dir)
    _write_reports(report, output_path)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Log unmodified plain text baseline failures for tender packets."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Directory of plain text tender dumps.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Report directory. Defaults to evals/out/<input name>.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest JSON. Defaults to <input dir>/manifest.json.",
    )
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--empty-page-chars", type=int, default=32)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_baseline_log(
        args.input_dir,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        empty_page_chars=args.empty_page_chars,
    )
    output_path = (
        Path(args.output_dir)
        if args.output_dir is not None
        else PROJECT_ROOT / "evals" / "out" / args.input_dir.name
    )
    print(f"documents: {report['corpus']['documents']}")
    print(f"chunks: {report['corpus']['chunks']}")
    print(f"json: {output_path / REPORT_JSON}")
    print(f"markdown: {output_path / REPORT_MARKDOWN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
