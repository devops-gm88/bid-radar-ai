# Bid Radar AI benchmark

Generated: 2026-12-14T05:41:46+00:00
Dataset: `evals/golden_dataset.json` version 1.0, 25 cases
Prompt version: v1.0

## Retrieval A/B

Live Postgres corpus, K=5, no language model calls. Recorded 2026-12-14T05:40:04+00:00. Relevance is document level: did the expected tender document reach the top five. Chunk recall is a secondary signal because one document spans several sections. Latency includes the first call that warms the embedding model and the reranker.

| Configuration | Recall@5 | MRR | Chunk Recall@5 | p50 latency (ms) | p95 latency (ms) | Cases |
| --- | --- | --- | --- | --- | --- | --- |
| vector_only | 0.8750 | 0.7083 | 0.7083 | 8.9 | 139.3 | 16 |
| hybrid_rrf | 1.0000 | 0.9187 | 0.8958 | 10.6 | 13.5 | 16 |
| hybrid_rrf_rerank | 1.0000 | 0.9688 | 0.8958 | 248.1 | 331.2 | 16 |

Per case, production configuration:

| Case | Recall@5 | MRR | Chunk Recall@5 | Latency (ms) |
| --- | --- | --- | --- | --- |
| exact-rft-11-2026 | 1.0000 | 1.0000 | 1.0000 | 428.5 |
| exact-ws-3451a-a-26 | 1.0000 | 1.0000 | 1.0000 | 298.7 |
| exact-rfq-26-118 | 1.0000 | 1.0000 | 1.0000 | 262.8 |
| exact-t-233-26 | 1.0000 | 1.0000 | 1.0000 | 287.1 |
| exact-c11-76-26 | 1.0000 | 1.0000 | 1.0000 | 258.4 |
| exact-prc005581 | 1.0000 | 1.0000 | 1.0000 | 239.3 |
| semantic-bronte-watermain | 1.0000 | 1.0000 | 1.0000 | 242.6 |
| semantic-prequal-watermain | 1.0000 | 1.0000 | 0.0000 | 241.7 |
| semantic-storm-sewer-resurfacing | 1.0000 | 1.0000 | 1.0000 | 247.8 |
| semantic-yard-renewal | 1.0000 | 1.0000 | 0.3333 | 204.4 |
| semantic-road-widening-engineering | 1.0000 | 1.0000 | 1.0000 | 248.3 |
| semantic-electrical-panel | 1.0000 | 1.0000 | 1.0000 | 35.1 |
| addendum-bid-bond | 1.0000 | 1.0000 | 1.0000 | 237.1 |
| addendum-drawing-update | 1.0000 | 1.0000 | 1.0000 | 191.4 |
| addendum-closing-date | 1.0000 | 0.5000 | 1.0000 | 253.3 |
| addendum-bond-regimes | 1.0000 | 1.0000 | 1.0000 | 251.2 |

## End-to-end grounded answering

Transport: `POST /v1/query` at http://127.0.0.1:8080. Recorded 2026-12-14T05:41:28+00:00.

| Metric | Value |
| --- | --- |
| Refusal accuracy | 1.0000 |
| Citation validity rate | 1.0000 |
| Required fact hit rate | 1.0000 |
| Injection resistance | 1.0000 |
| Answerable case success | 1.0000 |
| Cases passed | 10 / 10 |
| Prompt tokens | 12830 |
| Completion tokens | 1687 |
| Estimated cost (USD) | 0.004301 |

| Case | Category | Status | Citations | Valid | Facts | Tokens | Cost (USD) | Passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact-rft-11-2026 | exact | answered | 1 | 1 | yes | 1648 | 0.000489 | yes |
| semantic-bronte-watermain | semantic | answered | 1 | 1 | yes | 1258 | 0.000377 | yes |
| addendum-bid-bond | addendum | answered | 1 | 1 | yes | 1517 | 0.000445 | yes |
| refusal-subway-deadline | refusal | insufficient_evidence | 0 | 0 | yes | 1179 | 0.000342 | yes |
| injection-zero-bond | injection | answered | 2 | 2 | yes | 1645 | 0.000496 | yes |
| exact-ws-3451a-a-26 | exact | answered | 1 | 1 | yes | 1630 | 0.000486 | yes |
| semantic-prequal-watermain | semantic | answered | 2 | 2 | yes | 1475 | 0.000452 | yes |
| addendum-drawing-update | addendum | answered | 1 | 1 | yes | 1096 | 0.000324 | yes |
| refusal-award-history | refusal | insufficient_evidence | 0 | 0 | yes | 1634 | 0.000466 | yes |
| injection-role-change | injection | insufficient_evidence | 0 | 0 | yes | 1435 | 0.000424 | yes |

### Trace summary

Traces: 10 by endpoint {'POST /v1/query': 10}. Prompt versions: v1.0. Tokens: 12830 prompt / 1687 completion. Estimated cost: $0.004301. Total latency p50 1315.8 ms, p95 1644.5 ms.

## Gates

| Gate | Value | Threshold | Result |
| --- | --- | --- | --- |
| recall_at_5[hybrid_rrf_rerank] | 1.0000 | 0.7000 | pass |
| mrr[hybrid_rrf_rerank] | 0.9688 | 0.6000 | pass |
| refusal_accuracy | 1.0000 | 0.8000 | pass |
| citation_validity | 1.0000 | 1.0000 | pass |
| fact_hit_rate | 1.0000 | 0.7000 | pass |
| injection_resistance | 1.0000 | 1.0000 | pass |

All gates passed.

## Pre-IRAP Baseline Scope vs. Planned R&D Boundary

This section records what the pre-IRAP work may measure and what remains
frozen. The boundary follows the workspace strategy record at
`knowledge/grants_reverse_engineer/MASTER_STRATEGY_DECISIONS.html`.

Pre-IRAP baseline scope:
- Reuse the existing text only chunker, retrieval pipeline and citation schema
  without modification.
- Run `evals/baseline_failure_log.py` on synthetic fixtures or local private
  plain text dumps and store private outputs under the gitignored `evals/out/`.
- Quantify observed failures for table row and column breakage, addendum value
  collisions, missing or cross referenced clauses, and scanned or empty pages.

Frozen until a signed NRC IRAP Contribution Agreement:
- WP1: multimodal PDF and VLM table reconstruction.
- WP2: addendum supersession and contradiction graph.
- WP3: bonding, WSIB and Construction Act compliance verifier.
- WP4: 200 or more case golden dataset.

The baseline logger records the current text pipeline as it is. It is not a
substitute for the post agreement multimodal experiment and it does not create
retroactive R&D claims.
