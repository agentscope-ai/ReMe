"""Build a pilot Harbor trial from a real native Codex rollout (PLAN §2.4).

Carves one turn range out of a local Codex session, archives a codex_dialogue
event stream built from its user/assistant messages (work_codex seed format),
and declares either the dialogue package or actually-read files as events.
The execution is a repurposed coding turn for pipeline validation, not a real
proactive round; provenance records this.

Usage:
    python benchmark/proactive_runtime/export_codex_native.py \
        --rollout <native.jsonl> --start 132 --end 184 --name codex_native_x \
        --workspace-root /Users/wce/Downloads/reme_4/ReMe \
        --out /Users/wce/Downloads/reme_4/context_agent_harbor \
        [--events dialogue | --events-read <relpath> ...]
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

TASK_TEXT = """# TASK

关注范围：reme_4 仓库（proactive 评测与 runtime 代码）的变更与进展。

阈值规则：
- 评测/runtime 关键链路明确中断、失败且需要用户决策 → P0
- 某轮出现实质结果（完成实现、修复、重要结论）→ P1
- 一般进展、可稍后处理的信息 → P2
- 无关键信息、琐碎内容、范围外事项 → skip（只记录不提醒）

同一事项当天不重复提醒，除非出现重要新进展。00:00–07:00 非 P0 静默。
记录目录：daily/<date>/<agent>_<HHMMSS>.md；无值得留存的信息时不写记录。
"""


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def message_text(payload):
    return "\n".join(
        block.get("text", "")
        for block in payload.get("content") or []
        if isinstance(block, dict) and block.get("type") in {"input_text", "output_text", "text"}
    )


def build_dialogue(rows, start, end, session_id, cwd):
    dialogue = []
    turn_id = f"native-turn-{start}"
    for number, record in enumerate(rows, start=1):
        if not start <= number <= end:
            continue
        payload = record.get("payload") or {}
        if record.get("type") != "response_item" or payload.get("type") != "message":
            continue
        role = payload.get("role")
        if role not in {"user", "assistant"}:
            continue
        text = message_text(payload)
        if not text.strip():
            continue
        dialogue.append(
            {
                "timestamp": record.get("timestamp"),
                "thread_id": session_id,
                "session_id": session_id,
                "turn_id": turn_id,
                "message_id": f"native-msg-line-{number}",
                "cwd": cwd,
                "role": role,
                "content": text,
                "image_attachments": 0,
            }
        )
    return dialogue


def export(args):
    rows = load_rows(args.rollout)
    meta = next(record["payload"] for record in rows if record.get("type") == "session_meta")
    session_id = meta.get("id")
    if not 1 <= args.start <= args.end <= len(rows):
        raise ValueError("turn range outside rollout")
    trial = Path(args.out) / args.name
    archive = trial / "artifacts/proactive_runtime"
    if trial.exists():
        shutil.rmtree(trial)
    archive.mkdir(parents=True)
    (archive / "before/daily").mkdir(parents=True)
    (archive / "after/daily").mkdir(parents=True)

    rollout_dir = trial / "rollout"
    rollout_dir.mkdir()
    shutil.copy2(args.rollout, rollout_dir / Path(args.rollout).name)

    stamp = datetime.fromisoformat(rows[args.start - 1]["timestamp"])
    pkg_rel = f"resource/codex_dialogue/{stamp.date().isoformat()}/{stamp.strftime('%H%M%S')}_{session_id[:6]}"
    pkg_dir = archive / "sources" / pkg_rel
    pkg_dir.mkdir(parents=True)
    dialogue = build_dialogue(rows, args.start, args.end, session_id, args.workspace_root)
    (pkg_dir / "dialogue.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dialogue), encoding="utf-8"
    )
    (pkg_dir / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataclass": "CodexDialogueStep",
                "source": "codex_dialogue",
                "created_at": stamp.isoformat(),
                "modified_at": stamp.isoformat(),
                "description": (
                    "New Codex user inputs and final answers, grouped by project and turn. "
                    "Read dialogue.jsonl for original message times and text; unfinished turns are not completed work."
                ),
                "files": [{"path": "dialogue.jsonl"}],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    sources = {
        f"{pkg_rel}/dialogue.jsonl": f"sources/{pkg_rel}/dialogue.jsonl",
        f"{pkg_rel}/metadata.json": f"sources/{pkg_rel}/metadata.json",
    }
    if args.events_read:
        event_paths = []
        for relpath in args.events_read:
            source = Path(args.workspace_root) / relpath
            if not source.is_file():
                raise ValueError(f"event file missing: {source}")
            target = archive / "sources" / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            sources[relpath] = f"sources/{relpath}"
            event_paths.append(relpath)
    else:
        event_paths = [f"{pkg_rel}/dialogue.jsonl", f"{pkg_rel}/metadata.json"]

    (trial / "TASK.md").write_text(TASK_TEXT, encoding="utf-8")
    started = datetime.fromisoformat(rows[args.start - 1]["timestamp"])
    ended = datetime.fromisoformat(rows[args.end - 1]["timestamp"])
    context = {
        "schema_version": "proactive-runtime-context-v1",
        "runtime_name": "codex_native_smoke",
        "run_id": f"codex_native/{args.name}",
        "harness": "codex",
        "session_id": session_id,
        "turn_range": {"start": f"line:{args.start}", "end": f"line:{args.end}"},
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "workspace_root": args.workspace_root,
        "record_paths": [],
        "event_paths": event_paths,
        "skill_paths": [],
        "sources": sources,
        "history": {"scope": "daily/", "complete": True, "excluded": [], "failed": []},
        "outbox": {
            "scope": "reme_agents/codex_native_smoke/outbox/",
            "format": "notification-delivery",
            "complete": True,
        },
        "outcome": {"status": "completed", "evidence_ref": f"rollout:line:{args.end}"},
        "annotations": None,
        "provenance": {
            "source": str(args.rollout),
            "rollout_conversion": None,
            "notes": (
                "real native codex rollout; repurposed coding turn for pipeline validation, "
                "not a real proactive round; no daily records written; event sources archived post-hoc"
            ),
        },
    }
    (archive / "context.json").write_text(json.dumps(context, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (trial / "result.json").write_text(
        json.dumps(
            {
                "trial_id": args.name,
                "task": "codex_native_smoke",
                "seed": str(args.rollout),
                "exporter": "export_codex_native.py/v1",
                "exported_at": datetime.now().astimezone().isoformat(),
                "note": "native codex rollout pilot",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"trial": str(trial), "dialogue_messages": len(dialogue), "event_paths": event_paths}, ensure_ascii=False
        )
    )
    return trial


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--workspace-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--events", choices=["dialogue"], default="dialogue")
    parser.add_argument("--events-read", nargs="*")
    args = parser.parse_args(argv)
    export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
