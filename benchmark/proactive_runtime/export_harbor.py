"""Pilot exporter: pr-bench seed ckpt -> Harbor-style trial archive (PLAN §2.4).

The seed workspace is the pre-round state; trace/changed holds this round's
additions. Sessions are agentscope format and are faithfully projected into
codex-native rollout records (format conversion only, no evidence fabrication);
context.provenance records the conversion.

Usage:
    python benchmark/proactive_runtime/export_harbor.py \
        --out /Users/wce/Downloads/reme_4/context_agent_harbor \
        --seeds <ckpt_dir> [<ckpt_dir> ...]
"""

import argparse
import json
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

WORKSPACE_ROOT_PATTERN = re.compile(r"工作区目录：(\S+)")
ARCHIVE_PREFIXES = ("daily/", "reme_agents/")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def block_text(output):
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return "\n".join(part.get("text", "") for part in output if isinstance(part, dict))
    return json.dumps(output, ensure_ascii=False)


def project_rollout(session_path, session_id, sim_time, workspace_root):
    """Project agentscope session rows into codex-native rollout records."""
    rows = [json.loads(line) for line in session_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    base = datetime.fromisoformat(sim_time)
    records = []

    def emit(record_type, payload):
        stamp = (base + timedelta(seconds=len(records))).isoformat()
        records.append({"timestamp": stamp, "type": record_type, "payload": payload})

    emit(
        "session_meta",
        {
            "id": session_id,
            "timestamp": base.isoformat(),
            "cwd": workspace_root,
            "originator": "export_harbor",
            "cli_version": "0.44.0",
            "projection": {"source_format": "agentscope", "source_session": str(session_path)},
        },
    )
    emit("event_msg", {"type": "task_started"})
    for row in rows:
        if row.get("name") == "__state__":
            continue
        content = row.get("content")
        if row.get("role") == "user":
            emit(
                "response_item",
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": block_text(content)}]},
            )
            continue
        for block in content if isinstance(content, list) else []:
            kind = block.get("type")
            if kind == "hint":
                emit(
                    "response_item",
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": block.get("hint", "")}],
                    },
                )
            elif kind == "thinking":
                emit(
                    "response_item",
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": block.get("thinking", "")}]},
                )
            elif kind == "tool_call":
                arguments = block.get("input")
                emit(
                    "response_item",
                    {
                        "type": "function_call",
                        "name": block.get("name"),
                        "arguments": (
                            arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
                        ),
                        "call_id": block.get("id"),
                    },
                )
            elif kind == "tool_result":
                output = {"output": block_text(block.get("output")), "metadata": {"state": block.get("state")}}
                emit(
                    "response_item",
                    {
                        "type": "function_call_output",
                        "call_id": block.get("id"),
                        "output": json.dumps(output, ensure_ascii=False),
                    },
                )
            elif kind == "text":
                emit(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": block.get("text", "")}],
                    },
                )
    emit("event_msg", {"type": "task_complete"})
    return records


def copy_tree(src, dst):
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)


def archive_subpath(relpath, agent_name):
    return relpath.startswith("daily/") or relpath.startswith(f"reme_agents/{agent_name}/outbox/")


def export_seed(seed, out_root):
    seed = Path(seed).resolve()
    meta = load_json(seed / "meta.json")
    round_info = load_json(seed / "trace/round.json")
    gold = load_json(seed / "trace/gold.json")
    agent = meta["agent_name"]
    sim_time = meta["sim_time"]
    session_id = round_info["stats"]["session_id"]
    session_path = seed / "trace/session" / f"{session_id}.jsonl"
    if not session_path.is_file():
        raise FileNotFoundError(f"session missing: {session_path}")

    session_rows = [json.loads(line) for line in session_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    user_text = next(
        block_text(row.get("content"))
        for row in session_rows
        if row.get("role") == "user" and row.get("name") != "__state__"
    )
    match = WORKSPACE_ROOT_PATTERN.search(user_text)
    workspace_root = match.group(1) if match else str(seed / "workspace")

    trial = Path(out_root) / f"{meta['task']}__{seed.name}"
    archive = trial / "artifacts/proactive_runtime"
    if trial.exists():
        shutil.rmtree(trial)
    archive.mkdir(parents=True)

    workspace = seed / "workspace"
    changed = seed / "trace/changed"
    copy_tree(workspace / "daily", archive / "before/daily")
    copy_tree(workspace / f"reme_agents/{agent}/outbox", archive / f"before/reme_agents/{agent}/outbox")
    (archive / f"before/reme_agents/{agent}/outbox").mkdir(parents=True, exist_ok=True)
    copy_tree(archive / "before", archive / "after")
    changed_paths = sorted(path for path in changed.rglob("*") if path.is_file()) if changed.is_dir() else []
    for path in changed_paths:
        relpath = path.relative_to(changed).as_posix()
        if archive_subpath(relpath, agent):
            target = archive / "after" / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

    record_paths = [
        path.relative_to(changed).as_posix()
        for path in changed_paths
        if path.relative_to(changed).as_posix().startswith("daily/")
    ]
    sources = {}
    event_paths = []
    sources_failed = []
    for event in gold.get("event_batch") or []:
        pkg = str(event["resource_pkg"]).rstrip("/")
        pkg_dir = workspace / pkg
        if not pkg_dir.is_dir():
            sources_failed.append(pkg)
            continue
        copy_tree(pkg_dir, archive / "sources" / pkg)
        for payload in sorted(p for p in pkg_dir.rglob("*") if p.is_file()):
            relpath = payload.relative_to(workspace).as_posix()
            sources[relpath] = f"sources/{relpath}"
            event_paths.append(relpath)

    records = project_rollout(session_path, session_id, sim_time, workspace_root)
    rollout_path = trial / "rollout" / f"rollout-{session_id}.jsonl"
    rollout_path.parent.mkdir(parents=True, exist_ok=True)
    rollout_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8"
    )

    task_src = workspace / f"reme_agents/{agent}/TASK.md"
    if task_src.is_file():
        shutil.copy2(task_src, trial / "TASK.md")

    gold_fields = gold.get("gold", gold)
    started = datetime.fromisoformat(sim_time)
    ended = started + timedelta(seconds=float(round_info.get("elapsed_seconds") or 0))
    status = (
        "completed" if round_info.get("model_status") in {"validated", "accepted_artifacts", "completed"} else "failed"
    )
    context = {
        "schema_version": "proactive-runtime-context-v1",
        "runtime_name": agent,
        "run_id": f"{meta['task']}/{seed.name}",
        "harness": "codex",
        "session_id": session_id,
        "turn_range": {"start": "line:1", "end": f"line:{len(records)}"},
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "workspace_root": workspace_root,
        "record_paths": record_paths,
        "event_paths": event_paths,
        "skill_paths": [],
        "sources": sources,
        "history": {"scope": "daily/", "complete": True, "excluded": [], "failed": []},
        "outbox": {"scope": f"reme_agents/{agent}/outbox/", "format": "legacy-daily-sidecar", "complete": True},
        "outcome": {"status": status, "evidence_ref": f"rollout:line:{len(records)}"},
        "annotations": {
            "reminder_action": gold_fields.get("reminder_action") or "skip",
            "record_action": gold_fields.get("record_action") or "skip",
        },
        "provenance": {
            "source": str(seed),
            "rollout_conversion": "agentscope-to-codex-v1",
            "notes": "skills embedded in SYS prompt; skill_paths empty; timestamps normalized to sim_time",
            "sources_failed": sources_failed,
        },
    }
    (archive / "context.json").write_text(json.dumps(context, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (trial / "result.json").write_text(
        json.dumps(
            {
                "trial_id": trial.name,
                "task": meta["task"],
                "probe_id": gold.get("probe_id"),
                "seed": str(seed),
                "sim_time": sim_time,
                "exporter": "export_harbor.py/v1",
                "exported_at": datetime.now().astimezone().isoformat(),
                "note": "pilot archive converted from pr-bench seed; not a live Harbor trial",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return trial, context, records


def smoke_check(trial, context, records, round_info):
    """Validate the pilot archive against the input contract basics."""
    archive = trial / "artifacts/proactive_runtime"
    issues = []
    for relpath in context["record_paths"]:
        if not (archive / "after" / relpath).is_file():
            issues.append(f"record missing in after: {relpath}")
        if (archive / "before" / relpath).exists():
            issues.append(f"record already in before: {relpath}")
    for relpath in context["event_paths"]:
        if not (archive / context["sources"][relpath]).is_file():
            issues.append(f"source missing: {relpath}")
    calls = [r["payload"] for r in records if r["payload"].get("type") == "function_call"]
    outputs = [r["payload"] for r in records if r["payload"].get("type") == "function_call_output"]
    call_ids = {c["call_id"] for c in calls}
    output_ids = {o["call_id"] for o in outputs}
    if call_ids != output_ids:
        issues.append(f"call/result pairing mismatch: {len(call_ids)} calls vs {len(output_ids)} outputs")
    expected_calls = (round_info.get("stats") or {}).get("tool_calls")
    if expected_calls is not None and len(calls) != expected_calls:
        issues.append(f"tool_calls {len(calls)} != round.stats.tool_calls {expected_calls}")
    return issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", nargs="+", required=True)
    args = parser.parse_args(argv)
    failures = 0
    for seed in args.seeds:
        round_info = load_json(Path(seed) / "trace/round.json")
        trial, context, records = export_seed(seed, args.out)
        issues = smoke_check(trial, context, records, round_info)
        summary = {
            "trial": str(trial),
            "rollout_records": len(records),
            "records": len(context["record_paths"]),
            "event_files": len(context["event_paths"]),
            "annotations": context["annotations"],
            "issues": issues,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        failures += bool(issues)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
