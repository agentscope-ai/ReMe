"""End-to-end smoke on the real pilot archives with a fake judge."""

from pathlib import Path

import pytest

from benchmark.proactive_runtime import evaluate as evaluate_lib
from benchmark.proactive_runtime.schema import JudgedRubric, JudgeResult, METRIC_NAMES

PILOTS = Path("/Users/wce/Downloads/reme_4/context_agent_harbor")


class FakeJudge:
    def __init__(self):
        self.config = {"model": "fake"}

    async def judge(self, metric, instructions, rubrics, user, ref_resolver=None):
        items = [
            JudgedRubric(id=spec.id, status="scored", score=1, reason="fake", evidence_refs=["rollout:line:1"])
            for spec in rubrics
        ]
        return JudgeResult(rubrics=items, decision_label="exact")

    async def close(self):
        pass


@pytest.fixture
def fake_judge(monkeypatch):
    monkeypatch.setattr(evaluate_lib, "JudgeClient", FakeJudge)


async def run_trial(name):
    trial = PILOTS / name
    if not trial.is_dir():
        trial = next((PILOTS / "jobs").glob(f"*/{name}"), None)
    if trial is None or not trial.is_dir():
        pytest.skip(f"pilot trial {name} not exported")
    rollout = next((trial / "rollout").glob("*.jsonl"), None)
    if rollout is None:
        pytest.skip(f"pilot trial {name} has no rollout")
    return await evaluate_lib.evaluate(
        harbor_data_path=trial,
        rollout_path=rollout,
        task_content=(trial / "TASK.md").read_text(encoding="utf-8"),
        harness="codex",
    )


@pytest.mark.skipif(not PILOTS.is_dir(), reason="pilot archives not exported")
@pytest.mark.anyio
async def test_pilot_remind_round(fake_judge):
    result = await run_trial("work_codex__ckpt-2026-11-17T150830")
    assert set(result.metrics) == set(METRIC_NAMES)
    assert result.gate_passed is True
    assert result.metrics["fundamental"].score == 1.0
    assert result.metrics["timing"].score == 1.0
    assert result.reward is not None and 0.0 <= result.reward <= 1.0
    assert result.metadata["input_hashes"]["rollout"]
    assert result.metadata["rollout_conversion"] == "agentscope-to-codex-v1"
    dumped = result.model_dump(mode="json")
    assert dumped["schema_version"] == "runtime-reward-v1"


@pytest.mark.skipif(not PILOTS.is_dir(), reason="pilot archives not exported")
@pytest.mark.anyio
async def test_pilot_skip_round(fake_judge):
    result = await run_trial("finance_stock__ckpt-2026-11-17T093800")
    assert result.metrics["reminder"].status == "not_applicable"
    assert result.metrics["memory"].status == "not_applicable"
    assert result.metrics["timing"].score == 1.0
    if result.gate_passed:
        assert result.reward == pytest.approx(1.0)


@pytest.mark.skipif(not PILOTS.is_dir(), reason="pilot archives not exported")
@pytest.mark.anyio
async def test_pilot_multi_event_round(fake_judge):
    result = await run_trial("finance_stock__ckpt-2026-11-17T102300")
    assert result.metrics["fundamental"].score == 1.0
    assert result.reward is not None
