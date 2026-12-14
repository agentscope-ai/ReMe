"""Rebuild one proactive round's evidence inside a Harbor container and score it.

before = baked baseline (/opt/baseline), after = live workspace, rollout = the
agent's native codex rollout. Writes /logs/verifier/{reward.json,reward.txt,
runtime_reward.json}. reward.json holds only finite numeric scores; a null
total reward is omitted there and stays null in runtime_reward.json.
"""

import asyncio
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
DEFAULT_WORKSPACE = "/app/workspace" if Path("/app/workspace").is_dir() else "/logs/artifacts/app/workspace"
WORKSPACE = Path(os.environ.get("PRM_WORKSPACE", DEFAULT_WORKSPACE))
BASELINE = Path(os.environ.get("PRM_BASELINE", "/opt/baseline"))
LOGS = Path(os.environ.get("PRM_VERIFIER_LOGS", "/logs/verifier"))


def find_rollout():
    explicit = os.environ.get("PRM_ROLLOUT")
    if explicit:
        return Path(explicit)
    candidates = []
    for root in (
        Path("/logs/agent"),
        Path("/logs/artifacts"),
        Path.home() / ".codex" / "sessions",
        Path("/installed-agent"),
    ):
        if root.is_dir():
            candidates.extend(root.rglob("rollout-*.jsonl"))
    if not candidates:
        raise SystemExit("no native rollout-*.jsonl found under /logs/agent or ~/.codex/sessions")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def copy_tree(src, dst):
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)


def daily_files(root):
    daily = root / "daily"
    if not daily.is_dir():
        return {}
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in daily.rglob("*.md")
    }


def build_context(template, rollout, archive):
    rows = [json.loads(line) for line in rollout.read_text(encoding="utf-8").splitlines() if line.strip()]
    session_id = next((row["payload"].get("id") for row in rows if row.get("type") == "session_meta"), None)
    stamps = [row.get("timestamp") for row in rows if row.get("timestamp")]
    completed = any((row.get("payload") or {}).get("type") == "task_complete" for row in rows)
    before_daily = daily_files(archive / "before")
    record_paths = sorted(
        relpath for relpath, digest in daily_files(archive / "after").items() if before_daily.get(relpath) != digest
    )
    context = dict(template)
    context.update(
        session_id=session_id,
        workspace_root=str(WORKSPACE),
        record_paths=record_paths,
        turn_range={"start": "line:1", "end": f"line:{len(rows)}"},
        started_at=stamps[0] if stamps else None,
        ended_at=stamps[-1] if stamps else None,
        outcome={
            "status": "completed" if completed else "interrupted",
            "evidence_ref": f"rollout:line:{len(rows)}",
        },
    )
    return context


def main():
    template = json.loads((TESTS_DIR / "context_template.json").read_text(encoding="utf-8"))
    agent = template["runtime_name"]
    rollout = find_rollout()
    evidence = LOGS / "evidence"
    archive = evidence / "artifacts/proactive_runtime"
    copy_tree(BASELINE, archive / "before")
    copy_tree(WORKSPACE / "daily", archive / "after" / "daily")
    copy_tree(WORKSPACE / "reme_agents" / agent / "outbox", archive / "after" / "reme_agents" / agent / "outbox")
    for workspace_rel, archive_rel in template["sources"].items():
        source = BASELINE / workspace_rel
        if source.is_file():
            destination = archive / archive_rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    context = build_context(template, rollout, archive)
    (archive / "context.json").write_text(json.dumps(context, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    task_content = (WORKSPACE / "reme_agents" / agent / "TASK.md").read_text(encoding="utf-8")
    sys.path.insert(0, str(TESTS_DIR / "evaluator"))
    from proactive_runtime.evaluate import evaluate

    result = asyncio.run(
        evaluate(harbor_data_path=evidence, rollout_path=rollout, task_content=task_content, harness="codex")
    )
    dump = result.model_dump(mode="json")
    (LOGS / "runtime_reward.json").write_text(json.dumps(dump, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rewards = {}
    if result.reward is not None:
        rewards["reward"] = result.reward
    for name, metric in result.metrics.items():
        if metric.score is not None:
            rewards[name] = metric.score
    (LOGS / "reward.json").write_text(json.dumps(rewards, indent=2) + "\n", encoding="utf-8")
    if result.reward is not None:
        (LOGS / "reward.txt").write_text(f"{result.reward}\n", encoding="utf-8")
    print(json.dumps({"gate_passed": result.gate_passed, "reward": result.reward, "rewards": rewards}))


if __name__ == "__main__":
    main()
