# PRM: Proactive Round Metrics (M1–M5)

Offline scoring benchmark for ReMe proactive-agent (PA) trajectories. Input is one
round evidence bundle at a checkpoint — compatible with the `pr-bench` Phase 2 probe
output (`round.json`, `session/*.jsonl`, `artifacts/record.md`, `workspace_diff.json`,
`changed/`, optional `workspace/`) — plus an optional seed ckpt and probe gold.
Output is five metric scores and a weighted reward per trajectory.

Design and scoring contract: [SPEC.md](SPEC.md) (maps the `design/harness_metric_mapping.svg`
workflow steps to metrics; record contract follows `reme/schema/proactive_agent.py`
and the `proactive-record` skill).

| Metric | Step | What it measures | Method |
|---|---|---|---|
| M1 | read/commit | workflow completeness gate; fail ⇒ trajectory fail, no further scoring | rule |
| M2 | local search | necessary-history recall, NDCG, query quality, budget, recency | rule |
| M3 | frontmatter | reminder timing decision (skip/P0/P1/P2) vs gold | rule |
| M4 | frontmatter | reminder quality rubrics: facts, preference relevance, non-repetition | rule + optional LLM judge |
| M5 | body | link quality and summary quality (compression, novelty, searchability) | rule + optional LLM judge |

## Run

```bash
python benchmark/prm/run.py --bundle benchmark/prm/examples/good_round \
    --seed benchmark/prm/examples/seed --gold benchmark/prm/examples/gold.yaml
python benchmark/prm/run.py --trajectory runs/ --gold probes.yaml --out out/ --strict
python benchmark/prm/run.py --bundle <dir> --judge   # optional M4/M5 judge layer
```

Scoring is deterministic and offline by default (stdlib + PyYAML). `--judge` adds an
OpenAI-compatible judge for M4/M5 rubrics; configure `judge` in `config.yaml` or via
`PRM_JUDGE_BASE_URL` / `PRM_JUDGE_API_KEY` / `PRM_JUDGE_MODEL`. Weights and thresholds
live in `config.yaml`. Outputs: `report.json`, `report.md`, per-round `scorecards/`.

M4/M5 judge dimensions and their prompt descriptions are data in `rubrics.py`
(`DEFAULT_RUBRICS`); extend, override or replace them per metric via `rubrics`,
`rubrics_mode` and `rubrics_file` in `config.yaml` without touching metric code
(SPEC §2.6). Validate any real rollout ckpt before scoring:

```bash
python benchmark/prm/check_seed.py --seed <ckpt-dir> --gold probes.yaml --probe-id ST-P12
```

Backfill trace bundles into historical seed ckpts (teacher round_log + checkpoints,
legacy record conversion, lineage-checked session attachment; gaps flagged, never
fabricated), then score artifact-only bundles with the relaxed gate config:

```bash
python benchmark/prm/backfill_traces.py --pr-bench ../remy_pa/pr-bench --task finance_stock
python benchmark/prm/run.py --bundle <ckpt>/trace --seed <ckpt> \
    --config benchmark/prm/config_artifact_only.yaml
```

Upstream harness changes for native trace retention: `HARNESS_TRACE_PROPOSAL.md`.

Gold format is `pr-bench probes.yaml` plus optional `history_evidence`, `query_terms`,
`expected_links` fields (SPEC §1.4). Missing gold degrades gracefully: dependent
sub-scores become null and remaining weights renormalize.

Tests: `pytest tests/unit/test_prm_trajectory.py tests/unit/test_prm_run.py
tests/unit/test_prm_memory_metrics.py tests/unit/test_prm_proactive_metrics.py
tests/unit/test_prm_rubrics.py`.
