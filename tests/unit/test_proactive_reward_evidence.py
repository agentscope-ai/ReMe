"""Evidence loading tests: input errors vs evidence gaps (PLAN §2)."""

import json
from datetime import datetime

import pytest

from benchmark.proactive_runtime.evidence import EvidenceInputError, load_evidence, split_record


def build_trial(tmp_path, *, session="sess-1", harness="codex", record=True, event=True, history_complete=True):
    trial = tmp_path / "trial"
    archive = trial / "artifacts/proactive_runtime"
    (archive / "before/daily/2026-12-06").mkdir(parents=True)
    (archive / "after/daily/2026-12-07").mkdir(parents=True)
    (archive / "before/daily/2026-12-06/agent_090000.md").write_text(
        "---\nreminder_priority: P1\nreminder_message: 旧提醒\n---\n旧正文", encoding="utf-8"
    )
    if record:
        (archive / "after/daily/2026-12-07/agent_100000.md").write_text(
            "---\nreminder_priority: P0\nreminder_message: 新提醒\n---\n新正文", encoding="utf-8"
        )
    if event:
        (archive / "sources/resource/pkg").mkdir(parents=True)
        (archive / "sources/resource/pkg/data.jsonl").write_text('{"x":1}', encoding="utf-8")
    outbox = "reme_agents/agent/outbox/daily"
    (archive / f"before/{outbox}/2026-12-06").mkdir(parents=True)
    (archive / f"before/{outbox}/2026-12-06/agent_090000.json").write_text(
        '{"delivered_at":"2026-12-06T09:00:00+08:00"}', encoding="utf-8"
    )
    if record:
        (archive / f"after/{outbox}/2026-12-07").mkdir(parents=True)
        (archive / f"after/{outbox}/2026-12-07/agent_100000.json").write_text(
            '{"delivered_at":"2026-12-07T10:00:00+08:00"}', encoding="utf-8"
        )
    rollout = trial / "rollout.jsonl"
    rollout.write_text(
        json.dumps({"type": "session_meta", "payload": {"id": session}})
        + "\n"
        + json.dumps(
            {
                "type": "response_item",
                "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    context = {
        "schema_version": "proactive-runtime-context-v1",
        "runtime_name": "agent",
        "run_id": "agent/run1",
        "harness": harness,
        "session_id": "sess-1",
        "turn_range": {"start": "line:1", "end": "line:2"},
        "started_at": "2026-12-07T10:00:00+08:00",
        "ended_at": "2026-12-07T10:01:00+08:00",
        "workspace_root": "/ws",
        "record_paths": ["daily/2026-12-07/agent_100000.md"],
        "event_paths": ["resource/pkg/data.jsonl"],
        "skill_paths": [],
        "sources": {"resource/pkg/data.jsonl": "sources/resource/pkg/data.jsonl"},
        "history": {"scope": "daily/", "complete": history_complete},
        "outbox": {"scope": "reme_agents/agent/outbox/", "format": "legacy-daily-sidecar", "complete": True},
        "outcome": {"status": "completed"},
        "annotations": {"reminder_action": "P0", "record_action": "write"},
    }
    (archive / "context.json").write_text(json.dumps(context, ensure_ascii=False), encoding="utf-8")
    return trial, rollout


def test_load_ok(tmp_path):
    trial, rollout = build_trial(tmp_path)
    evidence = load_evidence(trial, rollout, "TASK 内容", "codex")
    assert len(evidence.before_records) == 1 and len(evidence.round_records) == 1
    assert evidence.reminder_priority == "P0" and evidence.reminder_message == "新提醒"
    assert evidence.history_reminders[0].digest == "旧提醒"
    assert evidence.event_texts["resource/pkg/data.jsonl"] == '{"x":1}'
    assert evidence.outbox_new == ["reme_agents/agent/outbox/daily/2026-12-07/agent_100000.json"]
    assert evidence.evidence_gaps == []
    assert set(evidence.input_hashes) == {"task_content", "rollout", "context"}
    assert evidence.round_records[0].timestamp == datetime(
        2026, 12, 7, 10, 0, tzinfo=evidence.context.started_at.tzinfo
    )


def test_input_errors(tmp_path):
    trial, rollout = build_trial(tmp_path)
    with pytest.raises(EvidenceInputError):
        load_evidence(tmp_path / "missing", rollout, "TASK", "codex")
    with pytest.raises(EvidenceInputError):
        load_evidence(trial, tmp_path / "missing.jsonl", "TASK", "codex")
    with pytest.raises(EvidenceInputError):
        load_evidence(trial, rollout, "  ", "codex")
    with pytest.raises(EvidenceInputError):
        load_evidence(trial, rollout, "TASK", "claudecode")
    other, other_rollout = build_trial(tmp_path / "other", session="sess-2")
    with pytest.raises(EvidenceInputError):
        load_evidence(trial, other_rollout, "TASK", "codex")


def test_turn_range_out_of_bounds(tmp_path):
    trial, rollout = build_trial(tmp_path)
    context_path = trial / "artifacts/proactive_runtime/context.json"
    context = json.loads(context_path.read_text())
    context["turn_range"] = {"start": "line:1", "end": "line:99"}
    context_path.write_text(json.dumps(context))
    with pytest.raises(EvidenceInputError):
        load_evidence(trial, rollout, "TASK", "codex")


def test_evidence_gaps(tmp_path):
    trial, rollout = build_trial(tmp_path, record=False, event=False, history_complete=False)
    evidence = load_evidence(trial, rollout, "TASK", "codex")
    assert evidence.round_records == []
    assert evidence.event_texts["resource/pkg/data.jsonl"] is None
    assert len(evidence.evidence_gaps) == 4
    assert any("outbox" in gap and "未采集" in gap for gap in evidence.evidence_gaps)
    assert evidence.outbox_new == []


def test_empty_history_vs_incomplete(tmp_path):
    trial, rollout = build_trial(tmp_path)
    archive = trial / "artifacts/proactive_runtime"
    for path in (archive / "before/daily").rglob("*.md"):
        path.unlink()
    evidence = load_evidence(trial, rollout, "TASK", "codex")
    assert evidence.before_records == [] and evidence.history_complete
    assert evidence.history_reminders == []


def test_split_record():
    frontmatter, body = split_record("---\nreminder_priority: P2\n---\n正文")
    assert frontmatter["reminder_priority"] == "P2" and body == "正文"
    assert split_record("无 frontmatter") == ({}, "无 frontmatter")
