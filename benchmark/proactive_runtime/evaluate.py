"""Four-parameter public entry and multi-dimensional reward aggregation.

Usage (single trial):
    python -m benchmark.proactive_runtime.evaluate --trial <trial_dir> [--out result.json]
Batch (outer layer):
    python -m benchmark.proactive_runtime.evaluate --trials <root_dir> --out report.json
"""

import argparse
import asyncio
import json
from pathlib import Path

from .evidence import load_evidence
from .judge import JudgeClient
from .metrics import fundamental, memory, reminder, retrieval, timing
from .schema import DIMENSION_WEIGHTS, RuntimeReward, aggregate_reward

RUBRIC_VERSION = "proactive-runtime-rubrics-v1"


async def evaluate(*, harbor_data_path, rollout_path, task_content, harness) -> RuntimeReward:
    """Score one declared proactive runtime execution from archived evidence."""
    evidence = load_evidence(harbor_data_path, rollout_path, task_content, harness)
    judge = JudgeClient()
    try:
        retrieval_result, recent_reminders = await retrieval.score(evidence, judge)
        metrics = {
            "fundamental": fundamental.score(evidence),
            "retrieval": retrieval_result,
            "timing": await timing.score(evidence, judge),
            "reminder": await reminder.score(evidence, judge, recent_reminders),
            "memory": await memory.score(evidence, judge),
        }
        gate_passed, reward = aggregate_reward(metrics)
        return RuntimeReward(
            runtime_name=evidence.context.runtime_name,
            run_id=evidence.context.run_id,
            harness=harness,
            gate_passed=gate_passed,
            reward=reward,
            metrics=metrics,
            metadata={
                "judge_model": judge.config["model"],
                "rubric_version": RUBRIC_VERSION,
                "dimension_weights": DIMENSION_WEIGHTS,
                "input_hashes": evidence.input_hashes,
                "evidence_gaps": evidence.evidence_gaps,
                "rollout_conversion": evidence.context.provenance.get("rollout_conversion"),
            },
        )
    finally:
        await judge.close()


def _trial_inputs(trial):
    rollouts = sorted((trial / "rollout").glob("*.jsonl")) if (trial / "rollout").is_dir() else []
    if len(rollouts) != 1:
        raise ValueError(f"trial {trial} must contain exactly one rollout jsonl, found {len(rollouts)}")
    task_path = trial / "TASK.md"
    if not task_path.is_file():
        raise ValueError(f"trial {trial} missing TASK.md")
    return rollouts[0], task_path.read_text(encoding="utf-8")


async def _run(trials, out):
    results = []
    for trial in trials:
        rollout, task_content = _trial_inputs(trial)
        result = await evaluate(
            harbor_data_path=trial, rollout_path=rollout, task_content=task_content, harness="codex"
        )
        results.append(result.model_dump(mode="json"))
        print(
            json.dumps(
                {"trial": str(trial), "gate_passed": result.gate_passed, "reward": result.reward}, ensure_ascii=False
            )
        )
    if out:
        Path(out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path)
    parser.add_argument("--trials", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.trial:
        trials = [args.trial]
    elif args.trials:
        trials = sorted(path for path in args.trials.iterdir() if (path / "artifacts/proactive_runtime").is_dir())
    else:
        parser.error("provide --trial or --trials")
    asyncio.run(_run(trials, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
