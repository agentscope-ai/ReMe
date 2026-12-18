"""Aggregation and contract tests for benchmark/proactive_runtime/schema.py."""

import pytest
from pydantic import ValidationError

from benchmark.proactive_runtime.schema import (
    DECISION_TABLE,
    DIMENSION_WEIGHTS,
    MetricResult,
    RubricResult,
    aggregate_metric,
    aggregate_reward,
)


def rubric(rid, score=None, status=None, weight=1.0):
    if status is None:
        status = "scored" if score is not None else "insufficient_evidence"
    return RubricResult(id=rid, status=status, score=score, weight=weight)


def metric(score=1.0, status="scored"):
    return MetricResult(status=status, score=score if status in ("scored", "partial") else None)


def test_binary_score_rejects_bool_float_scale():
    with pytest.raises(ValidationError):
        rubric("x", True)
    with pytest.raises(ValidationError):
        rubric("x", 0.5)
    with pytest.raises(ValidationError):
        rubric("x", 3)
    with pytest.raises(ValidationError):
        RubricResult(id="x", status="not_applicable", score=1)
    with pytest.raises(ValidationError):
        RubricResult(id="x", status="scored", score=None)


def test_weighted_mean_example_from_plan():
    result = aggregate_metric([rubric("a", 1, weight=2), rubric("b", 0), rubric("c", 1)])
    assert result.score == pytest.approx(0.75)
    assert result.status == "scored"
    assert result.coverage == 1.0


def test_partial_example_from_plan():
    result = aggregate_metric([rubric("a", 1), rubric("b", 1), rubric("c", 0), rubric("d")])
    assert result.status == "partial"
    assert result.score == pytest.approx(2 / 3)
    assert result.applicable_count == 4
    assert result.scored_count == 3
    assert result.passed_count == 2
    assert result.coverage == pytest.approx(0.75)


def test_status_table():
    assert aggregate_metric([rubric("a", status="not_applicable")]).status == "not_applicable"
    assert aggregate_metric([rubric("a")]).status == "insufficient_evidence"
    assert aggregate_metric([rubric("a", status="error")]).status == "error"
    assert aggregate_metric([rubric("a"), rubric("b", status="error")]).status == "error"
    assert aggregate_metric([rubric("a", 1), rubric("b", status="error")]).status == "partial"
    assert aggregate_metric([]).score is None
    assert aggregate_metric([rubric("a")]).coverage == 0.0
    assert aggregate_metric([rubric("a", status="not_applicable")]).coverage is None


def test_not_applicable_excluded_from_denominator():
    result = aggregate_metric([rubric("a", 1), rubric("b", status="not_applicable"), rubric("c")])
    assert result.applicable_count == 2
    assert result.coverage == pytest.approx(0.5)


def test_gate_semantics():
    assert aggregate_metric([rubric("a", 1)], gate=True).score == 1.0
    assert aggregate_metric([rubric("a", 0), rubric("b", 1)], gate=True).score == 0.0
    assert aggregate_metric([rubric("a", 1), rubric("b")], gate=True).score is None
    failed = aggregate_metric([rubric("a", 0), rubric("b")], gate=True)
    assert failed.status == "partial" and failed.score == 0.0
    assert aggregate_metric([rubric("a")], gate=True).score is None


def test_link_bonus():
    base = [rubric("compact", 1), rubric("facts_supported", 0)]
    linked = aggregate_metric(base + [rubric("valid_links", 1)], bonus_id="valid_links")
    assert linked.score == pytest.approx(0.6)
    assert linked.coverage == 1.0
    assert linked.applicable_count == 3
    no_bonus = aggregate_metric(base + [rubric("valid_links", 0)], bonus_id="valid_links")
    assert no_bonus.score == pytest.approx(0.5)
    unknown = aggregate_metric(base + [rubric("valid_links")], bonus_id="valid_links")
    assert unknown.score == pytest.approx(0.5)
    assert unknown.status == "scored"
    assert unknown.coverage == 1.0
    capped = aggregate_metric(
        [rubric("compact", 1), rubric("facts_supported", 1), rubric("valid_links", 1)], bonus_id="valid_links"
    )
    assert capped.score == 1.0
    only_link = aggregate_metric(
        [
            rubric("compact", status="not_applicable"),
            rubric("facts_supported", status="not_applicable"),
            rubric("valid_links", 1),
        ],
        bonus_id="valid_links",
    )
    assert only_link.score is None and only_link.status == "not_applicable"


def test_decision_table_is_binary_and_complete():
    assert set(DECISION_TABLE.values()) == {0, 1}
    assert DECISION_TABLE["exact"] == DECISION_TABLE["p0_p1"] == DECISION_TABLE["p2_skip"] == 1
    assert (
        DECISION_TABLE["p1_p2"]
        == DECISION_TABLE["cross_two"]
        == DECISION_TABLE["skip_p1"]
        == DECISION_TABLE["skip_p0"]
        == 0
    )


def metrics_map(m2=1.0, m3=1.0, m4=1.0, m5=1.0, gate=1.0, statuses=None):
    statuses = statuses or {}
    return {
        "fundamental": aggregate_metric([rubric("g", None if gate is None else int(gate))], gate=True),
        "retrieval": metric(m2, statuses.get("retrieval", "scored")),
        "timing": metric(m3, statuses.get("timing", "scored")),
        "reminder": metric(m4, statuses.get("reminder", "scored")),
        "memory": metric(m5, statuses.get("memory", "scored")),
    }


def test_reward_full_example():
    gate, reward = aggregate_reward(metrics_map(m2=0.8, m3=0.9, m4=0.75, m5=0.9))
    assert gate is True
    assert reward == pytest.approx(0.8325)


def test_reward_gate_rules():
    assert aggregate_reward(metrics_map(gate=0.0))[1] == 0.0
    assert aggregate_reward(metrics_map(gate=None))[1] is None
    assert aggregate_reward(metrics_map(statuses={"reminder": "partial"}))[1] is None
    assert aggregate_reward(metrics_map(statuses={"timing": "insufficient_evidence"}))[1] is None
    assert aggregate_reward(metrics_map(statuses={"memory": "error"}))[1] is None


def test_reward_renormalizes_not_applicable_dimensions():
    gate, reward = aggregate_reward(metrics_map(m2=0.5, statuses={"retrieval": "not_applicable"}))
    assert gate is True and reward == pytest.approx(1.0)
    all_na = metrics_map(statuses={name: "not_applicable" for name in DIMENSION_WEIGHTS})
    assert aggregate_reward(all_na)[1] is None


def test_reward_gate_failure_keeps_dimension_details():
    metrics = metrics_map(gate=0.0, m4=0.5)
    gate, reward = aggregate_reward(metrics)
    assert gate is False and reward == 0.0
    assert metrics["reminder"].score == 0.5


def test_resolve_ref_locatability(tmp_path):
    from datetime import datetime, timezone
    from benchmark.proactive_runtime.schema import Context, RuntimeEvidence

    (tmp_path / "before/daily/2026-12-07").mkdir(parents=True)
    (tmp_path / "before/daily/2026-12-07/a.md").write_text("l1\nl2\nl3\n", encoding="utf-8")
    (tmp_path / "sources/resource").mkdir(parents=True)
    (tmp_path / "sources/resource/data.jsonl").write_text("{}\n", encoding="utf-8")
    context = Context(
        runtime_name="agent",
        run_id="agent/run1",
        harness="codex",
        session_id="s",
        turn_range={"start": "line:1", "end": "line:5"},
        started_at=datetime(2026, 12, 7, tzinfo=timezone.utc),
        ended_at=datetime(2026, 12, 7, tzinfo=timezone.utc),
        workspace_root="/ws",
        sources={"resource/data.jsonl": "sources/resource/data.jsonl"},
    )
    evidence = RuntimeEvidence(context=context, task_content="T", archive_root=tmp_path, rollout_lines=5)
    assert evidence.resolve_ref("rollout:line:5")
    assert not evidence.resolve_ref("rollout:line:6")
    assert evidence.resolve_ref("before:daily/2026-12-07/a.md#L3")
    assert not evidence.resolve_ref("before:daily/2026-12-07/a.md#L999")
    assert not evidence.resolve_ref("before:daily/2026-12-07/missing.md#L1")
    assert evidence.resolve_ref("sources:resource/data.jsonl")
    assert not evidence.resolve_ref("sources:resource/missing.jsonl")
    assert not evidence.resolve_ref("before:../../etc/passwd")


def test_reward_link_bonus_null_does_not_void_total():
    metrics = metrics_map()
    metrics["memory"] = aggregate_metric(
        [rubric("compact", 1), rubric("facts_supported", 1), rubric("valid_links")],
        bonus_id="valid_links",
    )
    assert metrics["memory"].status == "scored" and metrics["memory"].score == 1.0
    gate, reward = aggregate_reward(metrics)
    assert gate is True and reward == pytest.approx(1.0)
