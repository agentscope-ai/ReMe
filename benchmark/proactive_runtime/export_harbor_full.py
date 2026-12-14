"""Convert pilot trial archives into a fully Harbor-compatible dataset + job.

Output layout under --root:
    tasks/<trial-name>/     native Harbor task package (task.toml, instruction.md,
                            environment/, tests/, solution/)
    jobs/<job-name>/        Harbor job folder (config/lock/result + one dir per trial
                            with config.json, lock.json, result.json, agent/trajectory.json
                            [ATIF-v1.8], verifier/reward.json, artifacts/manifest.json)

Existing trial dirs (artifacts/proactive_runtime, rollout/, TASK.md) are moved into
the job folder unchanged; the old custom result.json/reward.json are replaced by
Harbor-shaped files. Task content hashes follow harbor.publisher.packager so
`harbor lint` / `harbor view` accept the output. No harbor import is required here.

Usage:
    python benchmark/proactive_runtime/export_harbor_full.py \
        --root /Users/wce/Downloads/reme_4/context_agent_harbor \
        --job prm-pilot --rewards-glob '/tmp/prm_reward_<trial>.json'
"""

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from . import trajectory

TEMPLATES = Path(__file__).resolve().parent / "harbor_templates"
PACKAGE_ROOT = Path(__file__).resolve().parent
REME_ROOT = PACKAGE_ROOT.parent.parent / "reme"
TASK_ORG = "imrewce"
HARBOR_VERSION = "0.28.0"
CONTAINER_WORKSPACE = "/app/workspace"
IGNORED_NAMES = {"__pycache__", ".DS_Store"}
REME_SHIM_MODULES = {
    "constants.py": "constants.py",
    "utils/logger_utils.py": "utils/logger_utils.py",
    "schema/agent_outbox.py": "schema/agent_outbox.py",
    "schema/agent_inbox.py": "schema/agent_inbox.py",
    "schema/agent_skill.py": "schema/agent_skill.py",
    "schema/event.py": "schema/event.py",
    "schema/proactive_runtime.py": "schema/proactive_runtime.py",
    "schema/proactive_trace.py": "schema/proactive_trace.py",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def copy_tree(src, dst):
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*IGNORED_NAMES))


def iter_files(root):
    for path in sorted(root.rglob("*")):
        if path.is_file() and not any(part in IGNORED_NAMES for part in path.parts):
            yield path


def content_hash(task_dir):
    """Replicate harbor Packager.compute_content_hash (sorted rel paths + sha256)."""
    files = []
    for single in ("task.toml", "instruction.md", "README.md"):
        if (task_dir / single).is_file():
            files.append(task_dir / single)
    for directory in ("environment", "tests", "solution"):
        if (task_dir / directory).is_dir():
            files.extend(iter_files(task_dir / directory))
    files.sort(key=lambda path: path.relative_to(task_dir).as_posix())
    outer = hashlib.sha256()
    for path in files:
        relative = path.relative_to(task_dir).as_posix()
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        outer.update(f"{relative}\0{file_hash}\n".encode())
    return outer.hexdigest()


def rollout_meta(rollout_path):
    rows = [json.loads(line) for line in rollout_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = next((row["payload"] for row in rows if row.get("type") == "session_meta"), {})
    model = next(
        (
            row["payload"].get("model")
            for row in rows
            if row.get("type") == "turn_context" and row["payload"].get("model")
        ),
        None,
    )
    stamps = {number: row.get("timestamp") for number, row in enumerate(rows, start=1)}
    return meta, model, stamps


def atif_trajectory(rollout_path, context, meta, model, stamps):
    messages, tools, _final, _count = trajectory.parse_codex(
        rollout_path, context["turn_range"], context["workspace_root"]
    )
    events = [("message", item.line, item) for item in messages] + [("tool", item.line, item) for item in tools]
    events.sort(key=lambda event: event[1])
    steps = []
    for kind, line, item in events:
        step = {
            "step_id": len(steps) + 1,
            "source": "agent",
            "message": "",
            "extra": {"rollout_line": line, "turn_id": item.turn_id},
        }
        if stamps.get(line):
            step["timestamp"] = stamps[line]
        if kind == "message":
            step["source"] = {"user": "user", "assistant": "agent"}.get(item.role, "system")
            if item.kind == "reasoning":
                step["reasoning_content"] = item.text
            else:
                step["message"] = item.text
            if item.kind == "compaction":
                step["extra"]["compaction"] = True
        else:
            step["extra"].update(agent=item.agent, tool_kind=item.kind, succeeded=item.succeeded)
            arguments = item.arguments if isinstance(item.arguments, dict) else {"raw": item.arguments_raw}
            step["tool_calls"] = [{"tool_call_id": item.call_id, "function_name": item.name, "arguments": arguments}]
            step["observation"] = {"results": [{"source_call_id": item.call_id, "content": item.result_text or ""}]}
        steps.append(step)
    return {
        "schema_version": "ATIF-v1.8",
        "agent": {"name": "codex", "version": meta.get("cli_version") or "unknown", "model_name": model},
        "session_id": context["session_id"],
        "trajectory_id": context["run_id"],
        "notes": context["provenance"].get("notes"),
        "steps": steps,
    }


def round_instruction(messages, workspace_root):
    first = next((item for item in messages if item.role == "user" and item.kind == "message"), None)
    if first is None:
        raise ValueError("no user instruction message inside the declared turn range")
    return first.text.replace(workspace_root, CONTAINER_WORKSPACE)


def bundle_evaluator(tests_dir):
    evaluator = tests_dir / "evaluator"
    package = evaluator / "proactive_runtime"
    package.mkdir(parents=True, exist_ok=True)
    for name in ("__init__.py", "evaluate.py", "evidence.py", "judge.py", "schema.py", "trajectory.py"):
        shutil.copy2(PACKAGE_ROOT / name, package / name)
    copy_tree(PACKAGE_ROOT / "metrics", package / "metrics")
    copy_tree(PACKAGE_ROOT / "prompts", package / "prompts")
    shim = evaluator / "reme"
    for sub in ("", "utils", "schema"):
        init = shim / sub / "__init__.py"
        init.parent.mkdir(parents=True, exist_ok=True)
        init.write_text("", encoding="utf-8")
    for source, destination in REME_SHIM_MODULES.items():
        target = shim / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REME_ROOT / source, target)
    (evaluator / "README.md").write_text(
        "Bundled copy of benchmark/proactive_runtime plus the minimal reme modules it imports\n"
        "(logger utils and outbox/inbox schema, verbatim copies with empty package inits).\n",
        encoding="utf-8",
    )


def build_task_package(trial, tasks_root, context, messages, final_text):
    task_dir = tasks_root / trial.name
    archive = trial / "artifacts/proactive_runtime"
    agent = context["runtime_name"]
    task_dir.mkdir(parents=True, exist_ok=True)
    instruction = round_instruction(messages, context["workspace_root"])
    (task_dir / "instruction.md").write_text(instruction.rstrip() + "\n", encoding="utf-8")
    data = task_dir / "environment/data"
    copy_tree(archive / "before", data)
    for workspace_rel, archive_rel in context["sources"].items():
        source = archive / archive_rel
        if source.is_file():
            destination = data / workspace_rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    task_md = data / "reme_agents" / agent / "TASK.md"
    task_md.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trial / "TASK.md", task_md)
    provenance = dict(context["provenance"])
    home = str(Path.home())
    provenance["source"] = (provenance.get("source") or "").replace(home, "~")
    shutil.copy2(TEMPLATES / "Dockerfile", task_dir / "environment/Dockerfile")
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TEMPLATES / "test.sh", tests_dir / "test.sh")
    (tests_dir / "test.sh").chmod(0o755)
    shutil.copy2(TEMPLATES / "run_verifier.py", tests_dir / "run_verifier.py")
    template = {
        key: value
        for key, value in context.items()
        if key
        not in {"session_id", "turn_range", "started_at", "ended_at", "workspace_root", "record_paths", "outcome"}
    }
    write_json(tests_dir / "context_template.json", template)
    bundle_evaluator(tests_dir)
    solution = task_dir / "solution"
    files = solution / "files"
    files.mkdir(parents=True, exist_ok=True)
    outbox_scope = context["outbox"]["scope"]
    before_outbox = (
        {path.relative_to(archive / "before").as_posix() for path in iter_files(archive / "before" / outbox_scope)}
        if (archive / "before" / outbox_scope).is_dir()
        else set()
    )
    replay_paths = list(context["record_paths"])
    if (archive / "after" / outbox_scope).is_dir():
        for path in iter_files(archive / "after" / outbox_scope):
            relative = path.relative_to(archive / "after").as_posix()
            if relative not in before_outbox:
                replay_paths.append(relative)
    for relative in replay_paths:
        source = archive / "after" / relative
        if source.is_file():
            destination = files / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    event_reads = "\n".join(f"cat {CONTAINER_WORKSPACE}/{path} > /dev/null" for path in context["event_paths"])
    final_line = (final_text or "NO_KEY_INFORMATION").replace("'", "'\\''")
    solve = (
        "#!/bin/bash\nset -euo pipefail\n"
        f"cd {CONTAINER_WORKSPACE}\n"
        f"{event_reads}\n"
        "cp -a /solution/files/. .\n"
        f"echo '{final_line}'\n"
    )
    (solution / "solve.sh").write_text(solve, encoding="utf-8")
    (solution / "solve.sh").chmod(0o755)
    config = {
        "schema_version": "1.4",
        "task": {
            "name": f"{TASK_ORG}/{trial.name}",
            "description": f"Proactive runtime round {context['run_id']} ({agent})",
            "authors": [{"name": TASK_ORG}],
            "keywords": ["proactive-runtime", "reward-model", "memory"],
        },
        "metadata": {
            "runtime_name": agent,
            "run_id": context["run_id"],
            "annotations": context.get("annotations"),
            "provenance": provenance,
        },
        "verifier": {
            "timeout_sec": 900.0,
            "environment_mode": "separate",
            "network_mode": "allowlist",
            "allowed_hosts": ["dashscope.aliyuncs.com"],
            "env": {"DASHSCOPE_API_KEY": "${DASHSCOPE_API_KEY}"},
        },
        "agent": {"timeout_sec": 600.0},
        "environment": {"build_timeout_sec": 1200.0, "cpus": 2, "memory_mb": 4096},
        "artifacts": [
            {"source": "/app/workspace"},
            {"source": "/installed-agent/codex-home/sessions"},
        ],
    }
    (task_dir / "task.toml").write_text(dict_to_toml(config), encoding="utf-8")
    (task_dir / "README.md").write_text(
        f"# {trial.name}\n\n"
        f"Proactive runtime round `{context['run_id']}` converted from a pilot trial archive.\n\n"
        f"- instruction.md: the round trigger message (workspace paths rewritten to {CONTAINER_WORKSPACE}).\n"
        "- environment/data: pre-round workspace baseline (daily history, outbox, event sources, TASK.md).\n"
        "- tests/: verifier that rebuilds evidence from the baked baseline + live workspace + native\n"
        "  codex rollout and runs the bundled multi-dimensional reward model. reward.json contains only\n"
        "  finite numeric scores; a null total reward is omitted (see verifier/runtime_reward.json).\n"
        "  WARNING: Harbor job stats aggregate per key and silently skip trials without a `reward` key;\n"
        "  outer reports must count null-reward trials separately or apply a coverage filter, otherwise\n"
        "  dataset averages are inflated. Dimension scores in reward.json are not the total reward.\n"
        "- solution/: reference replay of the archived round (records/outbox diff + event reads),\n"
        "  not human-authored gold; use for pipeline admission only.\n",
        encoding="utf-8",
    )
    return task_dir


def toml_value(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        pairs = [f"{key} = {toml_value(item)}" for key, item in value.items() if item is not None]
        return "{" + ", ".join(pairs) + "}"
    raise TypeError(f"unsupported TOML value: {value!r}")


def dict_to_toml(data):
    lines = []

    def emit_table(table, prefix):
        if prefix:
            lines.append(f"[{prefix}]")
        for key, value in table.items():
            if value is not None and not isinstance(value, dict):
                lines.append(f"{key} = {toml_value(value)}")
        lines.append("")
        for key, value in table.items():
            if isinstance(value, dict):
                emit_table(value, f"{prefix}.{key}" if prefix else key)

    emit_table(data, "")
    return "\n".join(lines).strip() + "\n"


def numeric_rewards(reward):
    rewards = {}
    if reward.get("reward") is not None:
        rewards["reward"] = reward["reward"]
    for name, metric in reward["metrics"].items():
        if metric.get("score") is not None:
            rewards[name] = metric["score"]
    return rewards


def load_reward(trial, rewards_glob):
    if rewards_glob:
        candidate = Path(rewards_glob.replace("<trial>", trial.name))
        if candidate.is_file():
            data = load_json(candidate)
            return data[0] if isinstance(data, list) else data
    legacy = trial / "reward.json"
    if legacy.is_file():
        data = load_json(legacy)
        return data[0] if isinstance(data, list) else data
    converted = trial / "verifier/runtime_reward.json"
    if converted.is_file():
        return load_json(converted)
    raise ValueError(f"no runtime reward for {trial.name}; run evaluate first or pass --rewards-glob")


def build_trial_files(trial, task_name, task_digest, context, rollout_path, meta, model, stamps, reward):
    relative_task = f"tasks/{trial.name}"
    agent_config = {"name": "codex"}
    if model:
        agent_config["model_name"] = model
    trial_config = {
        "task": {"path": relative_task},
        "trial_name": trial.name,
        "agent": agent_config,
        "environment": {"type": "docker"},
        "verifier": {},
    }
    write_json(trial / "config.json", trial_config)
    task_lock = {
        "name": task_name,
        "type": "local",
        "digest": f"sha256:{task_digest}",
        "path": relative_task,
    }
    trial_lock = {"task": task_lock, "agent": agent_config, "environment": {"type": "docker"}, "verifier": {}}
    write_json(trial / "lock.json", trial_lock)
    rewards = numeric_rewards(reward)
    result = {
        "task_name": task_name,
        "trial_name": trial.name,
        "trial_uri": trial.resolve().as_uri(),
        "task_id": {"path": relative_task},
        "task_checksum": task_digest,
        "config": trial_config,
        "agent_info": {
            "name": "codex",
            "version": meta.get("cli_version") or "unknown",
            "model_info": {"name": model} if model else None,
        },
        "verifier_result": {"rewards": rewards},
        "started_at": context["started_at"],
        "finished_at": context["ended_at"],
        "agent_execution": {"started_at": context["started_at"], "finished_at": context["ended_at"]},
        "id": str(uuid5(NAMESPACE_URL, f"proactive-runtime/{context['run_id']}")),
    }
    write_json(trial / "result.json", result)
    write_json(trial / "agent/trajectory.json", atif_trajectory(rollout_path, context, meta, model, stamps))
    verifier = trial / "verifier"
    write_json(verifier / "runtime_reward.json", reward)
    write_json(verifier / "reward.json", rewards)
    if reward.get("reward") is not None:
        (verifier / "reward.txt").write_text(f"{reward['reward']}\n", encoding="utf-8")
    (verifier / "test-stdout.txt").write_text(
        json.dumps(
            {"trial": trial.name, "gate_passed": reward["gate_passed"], "reward": reward["reward"], "rewards": rewards},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    legacy_reward = trial / "reward.json"
    if legacy_reward.is_file():
        legacy_reward.unlink()
    archive = trial / "artifacts/proactive_runtime"
    entries = []
    for destination, scope in (
        ("proactive_runtime/before", "daily/ + outbox baseline"),
        ("proactive_runtime/after", "daily/ + outbox after round"),
        ("proactive_runtime/sources", "event source files"),
    ):
        directory = archive / destination.split("/", 1)[1]
        entries.append(
            {
                "source": f"{context['workspace_root']} ({scope})",
                "destination": destination,
                "type": "directory",
                "status": "ok" if directory.is_dir() and any(iter_files(directory)) else "empty",
            }
        )
    entries.append(
        {
            "source": "harness context metadata",
            "destination": "proactive_runtime/context.json",
            "type": "file",
            "status": "ok",
        }
    )
    write_json(trial / "artifacts/manifest.json", {"entries": entries})
    (trial / "trial.log").write_text(
        f"converted by export_harbor_full.py at {datetime.now().astimezone().isoformat()}\n"
        f"source provenance: {context['provenance'].get('source')}\n"
        f"rollout conversion: {context['provenance'].get('rollout_conversion')}\n",
        encoding="utf-8",
    )
    return trial_config, trial_lock, result


def build_job(job_dir, job_name, trial_entries):
    tasks = [{"path": f"tasks/{name}"} for name, _lock, _result in trial_entries]
    write_json(
        job_dir / "config.json",
        {"job_name": job_name, "n_concurrent_trials": 1, "tasks": tasks, "agents": [{"name": "codex"}]},
    )
    write_json(
        job_dir / "lock.json",
        {
            "n_concurrent_trials": 1,
            "retry": {},
            "harbor": {"version": HARBOR_VERSION},
            "trials": [lock for _name, lock, _result in trial_entries],
        },
    )
    started = min(result["started_at"] for _name, _lock, result in trial_entries)
    finished = max(result["finished_at"] for _name, _lock, result in trial_entries)
    write_json(
        job_dir / "result.json",
        {
            "id": str(uuid5(NAMESPACE_URL, f"proactive-runtime-job/{job_name}")),
            "started_at": started,
            "finished_at": finished,
            "n_total_trials": len(trial_entries),
            "stats": {"n_completed_trials": len(trial_entries), "n_errored_trials": 0},
        },
    )


def discover_trials(root, job_dir):
    candidates = [
        path for path in sorted(root.iterdir()) if path.is_dir() and (path / "artifacts/proactive_runtime").is_dir()
    ]
    if job_dir.is_dir():
        candidates.extend(
            path
            for path in sorted(job_dir.iterdir())
            if path.is_dir() and (path / "artifacts/proactive_runtime").is_dir()
        )
    return candidates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--job", default="prm-pilot")
    parser.add_argument("--rewards-glob", default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    tasks_root = root / "tasks"
    job_dir = root / "jobs" / args.job
    tasks_root.mkdir(parents=True, exist_ok=True)
    job_dir.mkdir(parents=True, exist_ok=True)
    trial_entries = []
    for trial in discover_trials(root, job_dir):
        context = load_json(trial / "artifacts/proactive_runtime/context.json")
        rollouts = sorted((trial / "rollout").glob("*.jsonl"))
        if len(rollouts) != 1:
            raise ValueError(f"{trial} needs exactly one rollout, found {len(rollouts)}")
        rollout_path = rollouts[0]
        reward = load_reward(trial, args.rewards_glob)
        messages, _tools, final_text, _count = trajectory.parse_codex(
            rollout_path, context["turn_range"], context["workspace_root"]
        )
        task_dir = build_task_package(trial, tasks_root, context, messages, final_text)
        digest = content_hash(task_dir)
        meta, model, stamps = rollout_meta(rollout_path)
        if trial.parent != job_dir:
            destination = job_dir / trial.name
            if destination.exists():
                raise ValueError(f"destination already exists: {destination}")
            shutil.move(str(trial), str(destination))
            trial = destination
            rollout_path = trial / "rollout" / rollout_path.name
        task_name = f"{TASK_ORG}/{trial.name}"
        _config, lock, result = build_trial_files(
            trial, task_name, digest, context, rollout_path, meta, model, stamps, reward
        )
        trial_entries.append((trial.name, lock, result))
        print(
            json.dumps(
                {"trial": trial.name, "task_digest": digest[:12], "reward": reward["reward"]}, ensure_ascii=False
            )
        )
    build_job(job_dir, args.job, trial_entries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
