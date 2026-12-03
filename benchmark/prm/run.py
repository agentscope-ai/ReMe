"""PRM benchmark runner: score PA trajectories (M1–M5) and aggregate rewards.

Usage:
    python benchmark/prm/run.py --bundle benchmark/prm/examples/good_round \
        --seed benchmark/prm/examples/seed --gold benchmark/prm/examples/gold.yaml
    python benchmark/prm/run.py --trajectory runs/ --gold probes.yaml --out out/ [--judge] [--strict]

M1 is a gate: a failed round marks the trajectory failed, later rounds are not
scored (fail-fast), and the trajectory reward is 0.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from benchmark.prm import trajectory as trajectory_lib  # noqa: E402
from benchmark.prm.metrics import m1, m2, m3, m4, m5  # noqa: E402
from benchmark.prm.textutil import weighted  # noqa: E402

# pylint: enable=wrong-import-position

DEFAULT_WEIGHTS = {"m2": 0.15, "m3": 0.20, "m4": 0.35, "m5": 0.30}
METRIC_MODULES = {"m2": m2, "m3": m3, "m4": m4, "m5": m5}


def load_config(path):
    """Load config."""
    if path is None:
        path = Path(__file__).resolve().parent / "config.yaml"
    path = Path(path)
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}


def score_bundle(bundle, config, seed=None, gold=None, judge=None):
    """One round: M1 gate first, then M2–M5; reward = gate * weighted mean."""
    traj = trajectory_lib.load_bundle(bundle, seed=seed, gold=gold)
    gate = m1.score(traj, config.get("m1"))
    card = {
        "bundle": str(bundle),
        "probe_id": traj.round_info.get("probe_id") or (traj.gold or {}).get("probe_id"),
        "task": (traj.gold or {}).get("task") or traj.meta.get("task"),
        "axis": (traj.gold or {}).get("axis"),
        "agent_name": traj.agent_name,
        "sim_time": traj.sim_time.isoformat() if traj.sim_time else None,
        "model": traj.round_info.get("model") or traj.meta.get("model"),
        "record_action": traj.record_action,
        "reminder_action": traj.reminder_action,
        "gate_passed": gate.passed,
        "metrics": {"m1": gate.to_dict()},
        "reward": 0.0,
        "status": "scored",
    }
    if not gate.passed:
        card["status"] = "gate_failed"
        for name in METRIC_MODULES:
            card["metrics"][name] = {"metric": name, "score": None, "reasons": ["m1 gate failed; not scored"]}
        return card
    scores = {}
    for name, module in METRIC_MODULES.items():
        result = module.score(traj, config.get(name), judge=judge)
        card["metrics"][name] = result.to_dict()
        scores[name] = result.score
    card["reward"] = weighted(scores, config.get("weights") or DEFAULT_WEIGHTS) or 0.0
    return card


def score_trajectory(bundles, config, seed=None, gold=None, judge=None):
    """Ordered rounds of one trajectory; fail-fast on the first M1 failure."""
    cards, failed = [], False
    for bundle in bundles:
        if failed:
            cards.append({"bundle": str(bundle), "status": "skipped_after_gate_fail", "reward": 0.0, "metrics": {}})
            continue
        card = score_bundle(bundle, config, seed=seed, gold=gold, judge=judge)
        cards.append(card)
        failed = not card.get("gate_passed", False)
    scored = [card for card in cards if card.get("status") == "scored"]
    reward = 0.0 if failed else (sum(card["reward"] for card in scored) / len(scored) if scored else 0.0)
    return {
        "rounds": cards,
        "round_count": len(cards),
        "gate_failed": failed,
        "reward": reward,
        "status": "fail" if failed else "pass",
    }


def _mean(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return sum(values) / len(values) if values else None


def summarize(trajectories):
    """Summarize."""
    cards = [
        card for traj in trajectories for card in traj["rounds"] if card.get("status") in ("scored", "gate_failed")
    ]
    summary = {
        "trajectories": len(trajectories),
        "rounds_scored": len(cards),
        "gate_pass_rate": _mean([1.0 if card.get("gate_passed") else 0.0 for card in cards]),
        "mean_reward": _mean([traj["reward"] for traj in trajectories]),
        "metric_means": {
            name: _mean([card["metrics"].get(name, {}).get("score") for card in cards])
            for name in ["m1"] + list(METRIC_MODULES)
        },
    }
    for key in ("task", "axis", "model"):
        groups = {}
        for card in cards:
            label = card.get(key)
            if label:
                groups.setdefault(label, []).append(card)
        if groups:
            summary[f"by_{key}"] = {
                label: {
                    "rounds": len(group),
                    "gate_pass_rate": _mean([1.0 if c.get("gate_passed") else 0.0 for c in group]),
                    "mean_reward": _mean([c["reward"] for c in group]),
                }
                for label, group in sorted(groups.items())
            }
    return summary


def render_markdown(report):
    """Render markdown."""
    lines = ["# PRM Benchmark Report", "", "## Summary", ""]
    summary = report["summary"]
    lines.append(f"- trajectories: {summary['trajectories']}  rounds scored: {summary['rounds_scored']}")
    for label, key in (("gate pass rate", "gate_pass_rate"), ("mean reward", "mean_reward")):
        value = summary[key]
        lines.append(f"- {label}: {value:.3f}" if value is not None else f"- {label}: n/a")
    lines += ["", "| metric | mean |", "|---|---|"]
    for name, value in summary["metric_means"].items():
        lines.append(f"| {name} | {value:.3f} |" if value is not None else f"| {name} | n/a |")
    lines += ["", "| # | trajectory | status | reward | gate |", "|---|---|---|---|---|"]
    for index, traj in enumerate(report["trajectories"], 1):
        first = traj["rounds"][0]["bundle"] if traj["rounds"] else "-"
        gate = "FAIL" if traj["gate_failed"] else "pass"
        lines.append(f"| {index} | {first} | {traj['status']} | {traj['reward']:.3f} | {gate} |")
    failures = [
        (card["bundle"], reason)
        for traj in report["trajectories"]
        for card in traj["rounds"]
        if card.get("status") == "gate_failed"
        for reason in card["metrics"]["m1"].get("reasons", [])
    ]
    if failures:
        lines += ["", "## Gate failures", ""]
        lines += [f"- `{bundle}`: {reason}" for bundle, reason in failures]
    return "\n".join(lines) + "\n"


def main(argv=None):
    """Main."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", help="one round evidence bundle directory")
    source.add_argument("--trajectory", help="trajectory root: one bundle or a tree of round bundles")
    parser.add_argument("--seed", help="seed ckpt directory (workspace/ + meta.json)")
    parser.add_argument("--gold", help="probes.yaml (list) or single gold JSON/YAML")
    parser.add_argument("--probe-id", help="select this probe from --gold")
    parser.add_argument("--config", help="metric config yaml (default: benchmark/prm/config.yaml)")
    parser.add_argument("--out", help="output directory for scorecards and report")
    parser.add_argument("--judge", action="store_true", help="enable the optional LLM judge layer (M4/M5)")
    parser.add_argument("--strict", action="store_true", help="exit 2 when any trajectory fails the M1 gate")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    judge = None
    if args.judge:
        from benchmark.prm.judge import JudgeClient

        judge = JudgeClient.from_config(config.get("judge") or {})

    gold = args.gold
    if gold and args.probe_id:
        gold = trajectory_lib.load_gold(gold, args.probe_id)
    root = Path(args.bundle or args.trajectory)
    bundles = trajectory_lib.discover_bundles(root)
    if not bundles:
        parser.error(f"no round bundles found under {root}")
    bundles.sort(
        key=lambda path: (
            (
                json.loads((path / "round.json").read_text()).get("sim_time", "")
                if (path / "round.json").is_file()
                else ""
            ),
            str(path),
        ),
    )
    trajectories = [score_trajectory(bundles, config, seed=args.seed, gold=gold, judge=judge)]
    report = {"summary": summarize(trajectories), "trajectories": trajectories}

    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
        cards_dir = out / "scorecards"
        cards_dir.mkdir(exist_ok=True)
        for index, traj in enumerate(trajectories):
            for round_index, card in enumerate(traj["rounds"]):
                name = f"{index:03d}_{round_index:03d}_{Path(card['bundle']).name}.json"
                (cards_dir / name).write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(render_markdown(report))
    if args.strict and any(traj["gate_failed"] for traj in trajectories):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
