"""Backfill PRM trace bundles into real pr-bench seed ckpts from durable artifacts.

Seed ckpts ship workspace/ + meta.json + manifest.sha256 but no per-round trace
bundle. This script reconstructs one bundle per seed from what survived:

- teacher source (default): phase1/<task>/round_log.json (round outcome), the next
  phase1 checkpoint (post-round workspace) for record + workspace diff, legacy-v2
  records converted to the main frontmatter contract, session jsonl when retained
  (full/shallow phase1 mem_session or --session-dir).
- probe source: an existing phase2 evidence run dir (--runs-dir/--model/--rep),
  rebased onto the seed and augmented with gold + suggestions.

Gaps are never fabricated: missing sessions yield artifact-only bundles
(round.json.session_available=false; score with m1.require_session=false).
Output goes to <ckpt>/trace/ by default (workspace/ and manifest untouched).

Usage:
    python benchmark/prm/backfill_traces.py --pr-bench ../remy_pa/pr-bench --task finance_stock
    python benchmark/prm/backfill_traces.py --pr-bench ../remy_pa/pr-bench --task finance_stock \
        --source probe --runs-dir ../remy_pa/pr-bench/phase2_evidence_light/runs_27b --model qwen3.5-27b
"""

import argparse
import json
import posixpath
import shutil
import sys
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from benchmark.prm import trajectory as lib  # noqa: E402
from benchmark.prm.textutil import markdown_links  # noqa: E402

# pylint: enable=wrong-import-position

PRIORITIES = ("P0", "P1", "P2")
SKIP_PREFIXES = ("mem_session/",)


def _snapshot(workspace):
    """sha256 per file; content identity only (mtimes differ across machines)."""
    entries = {}
    for path in sorted(workspace.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(workspace).as_posix()
        if rel.startswith(SKIP_PREFIXES):
            continue
        stat = path.stat()
        entries[rel] = (sha256(path.read_bytes()).hexdigest(), stat.st_size)
    return entries


def workspace_diff(pre, post):
    """New/modified/deleted entries between two workspace snapshots."""
    before, after = _snapshot(pre), _snapshot(post)
    diff = []
    for rel, (digest, size) in after.items():
        old = before.get(rel)
        if old is None:
            diff.append({"path": rel, "kind": "new", "size": size})
        elif old[0] != digest:
            diff.append({"path": rel, "kind": "modified", "size": size})
    for rel, entry in before.items():
        if rel not in after:
            diff.append({"path": rel, "kind": "deleted", "size": entry[1]})
    return diff


def _ckpt_time(name):
    try:
        return datetime.strptime(name.removeprefix("ckpt-"), "%Y-%m-%dT%H%M%S")
    except ValueError:
        return None


def post_round_workspace(pr_bench, task, sim_time):
    """The next pre-round checkpoint equals this round's post-round state."""
    checkpoints = pr_bench / "phase1" / task / "checkpoints"
    moment = sim_time.replace(tzinfo=None, second=0, microsecond=0) if sim_time else None
    candidates = []
    if checkpoints.is_dir() and moment is not None:
        for directory in checkpoints.iterdir():
            stamp = _ckpt_time(directory.name)
            if stamp is not None and stamp > sim_time.replace(tzinfo=None):
                candidates.append((stamp, directory))
    if candidates:
        return min(candidates)[1] / "workspace"
    for fallback in (pr_bench / "build" / task / "workspace", pr_bench / "phase1" / task / "workspace"):
        if fallback.is_dir():
            return fallback
    return None


def pre_round_workspace(pr_bench, task, sim_time):
    """Same-lineage pre-round checkpoint (probe ckpts exact, grid ckpts +1s)."""
    checkpoints = pr_bench / "phase1" / task / "checkpoints"
    if sim_time is None or not checkpoints.is_dir():
        return None
    for delta in (0, 1):
        stamp = sim_time.replace(tzinfo=None) + timedelta(seconds=delta)
        directory = checkpoints / f"ckpt-{stamp:%Y-%m-%dT%H%M%S}" / "workspace"
        if directory.is_dir():
            return directory
    return None


def locate_round_record(workspace, agent, sim_time):
    """daily/<date>/<agent>_<HHMMSS>[_n].md in the post-round workspace."""
    if workspace is None or sim_time is None:
        return None, None
    day = workspace / "daily" / sim_time.date().isoformat()
    stem = f"{agent}_{sim_time:%H%M%S}"
    for suffix in [""] + [f"_{index}" for index in range(1, 10)]:
        path = day / f"{stem}{suffix}.md"
        if path.is_file():
            return path.relative_to(workspace).as_posix(), path.read_text(encoding="utf-8")
    return None, None


def legacy_reminder_text(workspace, agent, sim_time):
    """Legacy-v2 reminder sidecar for the round, if present."""
    directory = workspace / "reme_agents" / agent / "reminder" / sim_time.date().isoformat()
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob(f"*{sim_time:%H%M%S}*.md")):
        return path.read_text(encoding="utf-8")
    return None


def to_main_contract(record_text, reminder_text):
    """Convert legacy action/priority frontmatter to reminder_priority/reminder_message."""
    metadata, body = lib.split_record(record_text)
    if "reminder_priority" in metadata:
        return record_text, "main"
    if metadata.get("action") == "skip":
        return None, "legacy-skip"
    priority, message = "skip", ""
    if reminder_text:
        reminder_meta, reminder_body = lib.split_record(reminder_text)
        action = reminder_meta.get("action")
        if action in PRIORITIES:
            priority = action
        elif action == "write" and reminder_meta.get("priority") in PRIORITIES:
            priority = reminder_meta["priority"]
        message = reminder_body.strip()
    if priority != "skip" and not message:
        priority = "skip"
    header = yaml.safe_dump(
        {"reminder_priority": priority, "reminder_message": message},
        allow_unicode=True,
        sort_keys=True,
    )
    return f"---\n{header}---\n{body}", "legacy-v2-converted"


def find_session(pr_bench, task, agent, sim_time, session_dir=None):
    """Locate a retained session jsonl within the seed's own replay lineage."""
    session_id = None
    refs = pr_bench / "phase1" / task / "workspace" / "reme_agents" / agent / "sessions.jsonl"
    if refs.is_file():
        for line in refs.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("created_at") == sim_time.isoformat():
                session_id = record["session_id"]
    directories = [Path(session_dir)] if session_dir else []
    directories.append(pr_bench / "phase1" / task / "workspace" / "mem_session" / "agentscope")
    for directory in directories:
        if session_id and (directory / f"{session_id}.jsonl").is_file():
            return directory / f"{session_id}.jsonl", session_id
    return None, session_id


def suggest_evidence(seed_workspace, record_relpath, record_body, session_path, gold):
    """Derive reviewable history_evidence/query_terms from record links and search hits."""
    history = {record.path for record in lib.list_history_records(seed_workspace)}
    evidence = {}
    if record_relpath:
        base = Path(record_relpath).parent.as_posix()
        for target in markdown_links(record_body):
            resolved = posixpath.normpath(posixpath.join(base, target))
            if resolved in history:
                evidence[resolved] = {"path": resolved, "keywords": []}
    if session_path:
        messages = list(lib.iter_session_messages(session_path.parent))
        for call in lib.extract_tool_calls(messages):
            if call.kind != "local_search":
                continue
            for rel in history:
                if rel in call.output_text or Path(rel).name in call.output_text:
                    evidence.setdefault(rel, {"path": rel, "keywords": []})
    fields = (gold or {}).get("gold", gold or {})
    return {
        "history_evidence": list(evidence.values()),
        "query_terms": fields.get("must_mention") or [],
        "note": "derived from record links / teacher search hits; review before adopting into probes.yaml",
    }


def _write_bundle(bundle, payload):
    bundle.mkdir(parents=True, exist_ok=True)
    for name, content in payload.items():
        if name in ("session", "changed"):
            continue
        (bundle / name).write_text(json.dumps(content, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def backfill_seed(seed, pr_bench, out=None, source="teacher", runs_dir=None, model=None, rep="rep1", session_dir=None):
    """Assemble one trace bundle; returns a status row for the summary report."""
    seed = Path(seed).resolve()
    meta = json.loads((seed / "meta.json").read_text(encoding="utf-8"))
    task, agent = meta["task"], meta["agent_name"]
    work_task = f"{task}_shallow" if seed.name.endswith("-shallow") else task
    sim_time = datetime.fromisoformat(meta["sim_time"])
    bundle = Path(out) if out else seed / "trace"
    row = {"seed_id": meta.get("seed_id"), "bundle": str(bundle), "source": source}
    if meta.get("cold_start"):
        row["status"] = "no_round"
        return row
    if bundle.exists():
        shutil.rmtree(bundle)
    probes = pr_bench / "probes.yaml"
    probe_id = (meta.get("probes_at_this_seed") or [None])[0]
    gold = lib.load_gold(probes, probe_id) if probe_id and probes.is_file() else None
    seed_workspace = seed / "workspace"
    if gold is not None:
        fields = gold.get("gold", gold)
        missing = [
            event["resource_pkg"]
            for event in fields.get("event_batch") or []
            if not (seed_workspace / str(event["resource_pkg"]).rstrip("/")).is_dir()
        ]
        if missing:
            row["gold_mismatch"] = missing
            gold = None
    session_path, session_id = None, None
    if source == "probe":
        origin = Path(runs_dir) / probe_id / model / rep
        if not origin.is_dir():
            row["status"] = "missing_probe_run"
            return row
        round_info = json.loads((origin / "round.json").read_text(encoding="utf-8"))
        bundle.mkdir(parents=True, exist_ok=True)
        for name in ("workspace_diff.json", "round.json"):
            if (origin / name).is_file():
                shutil.copy2(origin / name, bundle / name)
        for directory in ("artifacts", "changed", "session"):
            if (origin / directory).is_dir():
                shutil.copytree(origin / directory, bundle / directory, dirs_exist_ok=True)
        record_text = (
            (bundle / "artifacts" / "record.md").read_text(encoding="utf-8")
            if (bundle / "artifacts" / "record.md").is_file()
            else None
        )
        record_relpath = None
        contract = "main"
        session_files = list((bundle / "session").glob("*.jsonl")) if (bundle / "session").is_dir() else []
        session_path = session_files[0] if session_files else None
    else:
        log_path = pr_bench / "phase1" / task / "round_log.json"
        entries = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else []
        entry = next((item for item in entries if item.get("sim_time") == sim_time.isoformat()), None)
        if entry is None:
            row["status"] = "no_round"
            return row
        post = post_round_workspace(pr_bench, work_task, sim_time)
        record_relpath, record_text = locate_round_record(post, agent, sim_time)
        contract = "main"
        if record_text is not None:
            record_text, contract = to_main_contract(record_text, legacy_reminder_text(post, agent, sim_time))
        session_path, session_id = find_session(pr_bench, work_task, agent, sim_time, session_dir)
        if session_path is not None and gold is not None:
            messages = list(lib.iter_session_messages(session_path.parent))
            read = set()
            for call in lib.extract_tool_calls(messages):
                if call.kind == "read" and call.file_path:
                    read.add(call.file_path)
            fields = gold.get("gold", gold)
            aligned = any(
                any(str(event["resource_pkg"]).rstrip("/") in path for path in read)
                for event in fields.get("event_batch") or []
            )
            if not aligned:
                row["session_mismatch"] = True
                session_path = None
        round_info = {
            **entry,
            "agent_name": agent,
            "session_id": session_id,
            "record_relpath": record_relpath,
            "provenance": f"phase1/{work_task} round_log+checkpoints",
        }
        if post is not None:
            pre = pre_round_workspace(pr_bench, work_task, sim_time) or seed_workspace
            diff = workspace_diff(pre, post)
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / "workspace_diff.json").write_text(
                json.dumps(diff, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
            for item in diff:
                if item["kind"] == "deleted" or item["path"].startswith("reme_agents/Remy/"):
                    continue
                target = bundle / "changed" / item["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(post / item["path"], target)
        row["contract"] = contract
    bundle.mkdir(parents=True, exist_ok=True)
    round_info["session_available"] = session_path is not None
    if row.get("session_mismatch"):
        round_info["session_mismatch"] = True
    if row.get("gold_mismatch"):
        round_info["gold_mismatch"] = row["gold_mismatch"]
    if session_path is not None:
        round_info["session_source"] = str(session_path)
        messages = list(lib.iter_session_messages(session_path.parent))
        legacy = any(
            "/reminder/" in (call.file_path or "") or Path(call.file_path or "").name.startswith(".round-")
            for call in lib.extract_tool_calls(messages)
            if call.kind == "write"
        )
        round_info["session_contract"] = "legacy-v2" if legacy else "main"
    round_info.setdefault("probe_id", probe_id)
    round_info.setdefault("sim_time", sim_time.isoformat())
    round_info.setdefault("agent_name", agent)
    payload = {
        "round.json": round_info,
        "meta.json": {**meta, "backfill": {"source": source, "pr_bench": str(pr_bench), "contract": contract}},
    }
    if gold is not None:
        payload["gold.json"] = gold
    if record_text is not None:
        (bundle / "artifacts").mkdir(parents=True, exist_ok=True)
        (bundle / "artifacts" / "record.md").write_text(record_text, encoding="utf-8")
    if session_path is not None and source != "probe":
        (bundle / "session").mkdir(parents=True, exist_ok=True)
        shutil.copy2(session_path, bundle / "session" / session_path.name)
    _write_bundle(bundle, payload)
    suggestions = suggest_evidence(seed_workspace, record_relpath, record_text or "", session_path, gold)
    (bundle / "gold_suggestions.json").write_text(
        json.dumps(suggestions, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    row["status"] = "complete" if session_path is not None else "artifact_only"
    row["record_action"] = round_info.get("record_action")
    row["reminder_action"] = round_info.get("reminder_action") or round_info.get("priority")
    row["history_evidence_suggestions"] = len(suggestions["history_evidence"])
    return row


def main(argv=None):
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pr-bench", required=True)
    parser.add_argument("--task", action="append", help="repeatable; default all tasks under seeds/")
    parser.add_argument("--out", help="bundle root mirroring <task>/<ckpt>; default <ckpt>/trace in place")
    parser.add_argument("--source", choices=("teacher", "probe"), default="teacher")
    parser.add_argument("--runs-dir", help="phase2 evidence runs root (probe source)")
    parser.add_argument("--model", help="model column under runs-dir (probe source)")
    parser.add_argument("--rep", default="rep1")
    parser.add_argument("--session-dir", help="extra directory to search retained session jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", help="write summary json here")
    args = parser.parse_args(argv)
    pr_bench = Path(args.pr_bench).resolve()
    tasks = args.task or sorted(path.name for path in (pr_bench / "seeds").iterdir() if path.is_dir())
    rows = []
    for task in tasks:
        seeds = sorted((pr_bench / "seeds" / task).glob("ckpt-*"))
        if args.limit:
            seeds = seeds[: args.limit]
        for seed in seeds:
            out = Path(args.out) / task / seed.name if args.out else None
            if args.dry_run:
                rows.append(
                    {"seed_id": f"{task}/{seed.name}", "bundle": str(out or seed / "trace"), "status": "dry_run"},
                )
                continue
            rows.append(
                backfill_seed(
                    seed,
                    pr_bench,
                    out=out,
                    source=args.source,
                    runs_dir=args.runs_dir,
                    model=args.model,
                    rep=args.rep,
                    session_dir=args.session_dir,
                ),
            )
    summary = {"rows": rows, "counts": {}}
    for row in rows:
        summary["counts"][row["status"]] = summary["counts"].get(row["status"], 0) + 1
    print(json.dumps(summary["counts"], ensure_ascii=False))
    for row in rows:
        print(f"{row['status']:>18}  {row['seed_id']}  -> {row['bundle']}")
    if args.report:
        Path(args.report).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
