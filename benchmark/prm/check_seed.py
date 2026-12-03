"""Validate a real rollout ckpt seed against the PRM input contract.

Usage:
    python benchmark/prm/check_seed.py --seed remy_pa/pr-bench/seeds/finance_stock/ckpt-2026-11-17T102300 \
        --gold remy_pa/pr-bench/probes.yaml --probe-id ST-P12
"""

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from benchmark.prm import trajectory as lib  # noqa: E402

# pylint: enable=wrong-import-position


def check_seed(seed, gold_path=None, probe_id=None):
    """Report history corpus stats, contract conformance and gold coverage."""
    seed = Path(seed).resolve()
    workspace = seed / "workspace" if (seed / "workspace").is_dir() else seed
    if not workspace.is_dir():
        raise FileNotFoundError(workspace)
    meta = json.loads((seed / "meta.json").read_text(encoding="utf-8")) if (seed / "meta.json").is_file() else {}
    records = lib.list_history_records(workspace)
    priorities = {}
    for record in records:
        priority = record.metadata.get("reminder_priority")
        priorities[priority] = priorities.get(priority, 0) + 1
    contract_keys = {"reminder_priority", "reminder_message"}
    report = {
        "seed": str(seed),
        "agent_name": meta.get("agent_name"),
        "sim_time": meta.get("sim_time"),
        "cold_start": bool(meta.get("cold_start")),
        "record_files": len(records),
        "daily_dirs": len({Path(record.path).parent.as_posix() for record in records}),
        "date_range": [records[0].path, records[-1].path] if records else [],
        "reminder_records": sum(count for priority, count in priorities.items() if priority in ("P0", "P1", "P2")),
        "by_priority": priorities,
        "searchable_history_chars": sum(len(record.body) for record in records),
        "timestamps_parsed": all(record.timestamp is not None for record in records),
        "frontmatter_contract": all(set(record.metadata) <= contract_keys for record in records),
        "violations": [],
    }
    if records and not report["timestamps_parsed"]:
        report["violations"].append("some record timestamps unparseable")
    if not report["frontmatter_contract"]:
        report["violations"].append("record frontmatter has fields beyond reminder_priority/reminder_message")
    if not records and not report["cold_start"]:
        report["violations"].append("no history records and seed is not marked cold_start")
    if gold_path:
        gold = lib.load_gold(gold_path, probe_id)
        fields = gold.get("gold", gold)
        traj = lib.RoundTrajectory(
            bundle_dir=seed,
            meta=meta,
            gold=gold,
            seed_workspace=workspace,
        )
        evidence = fields.get("history_evidence") or []
        report["gold"] = {
            "probe_id": gold.get("probe_id"),
            "record_action": fields.get("record_action"),
            "reminder_action": fields.get("reminder_action"),
            "event_packages": {pkg: len(files) for pkg, files in traj.event_payload_paths().items()},
            "payload_chars": traj.event_payload_chars(),
            "has_history_evidence": bool(evidence),
            "evidence_present": [
                {"path": item.get("path"), "exists": (workspace / str(item.get("path"))).is_file()}
                for item in evidence
                if item.get("path")
            ],
        }
        if not evidence:
            report["gold"]["note"] = "gold 无 history_evidence：M2 recall/ndcg 将记 null 并权重归一"
        missing = [item["path"] for item in report["gold"]["evidence_present"] if not item["exists"]]
        if missing:
            report["violations"].append(f"gold history_evidence paths missing in seed: {missing}")
    return report


def main(argv=None):
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--gold")
    parser.add_argument("--probe-id")
    args = parser.parse_args(argv)
    report = check_seed(args.seed, args.gold, args.probe_id)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 2 if report["violations"] else 0


if __name__ == "__main__":
    sys.exit(main())
