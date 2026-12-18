"""Load the Harbor archive + native rollout into unified RuntimeEvidence.

Input errors (identity/scope/association) raise EvidenceInputError; missing
material after identity is confirmed becomes an evidence gap (PLAN §2).
"""

import hashlib
import re
from datetime import datetime
from pathlib import Path

import yaml

from .schema import Context, RecordEvidence, RecentReminder, RuntimeEvidence, RECENT_REMINDER_LIMIT
from . import trajectory

_FRONTMATTER = re.compile(r"\A(?:[ \t]*\r?\n)*---[ \t]*\r?\n(.*?)^---[ \t]*(?=\r?$)", re.MULTILINE | re.DOTALL)
_RECORD_STAMP = re.compile(r"daily/(\d{4}-\d{2}-\d{2})/[^/]*_(\d{6})(?:_\d+)?\.md$")


class EvidenceInputError(ValueError):
    """Archive/rollout identity, scope or association cannot be confirmed."""


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_record(text):
    match = _FRONTMATTER.match(text)
    if not match:
        return {}, text
    try:
        frontmatter = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        frontmatter = {}
    return (frontmatter if isinstance(frontmatter, dict) else {}), text[match.end() :].lstrip("\r\n")


def record_timestamp(relpath, tzinfo=None):
    match = _RECORD_STAMP.search(relpath)
    if not match:
        return None
    return datetime.strptime(f"{match.group(1)} {match.group(2)}", "%Y-%m-%d %H%M%S").replace(tzinfo=tzinfo)


def _record(relpath, text, tzinfo=None):
    frontmatter, body = split_record(text)
    priority = frontmatter.get("reminder_priority")
    message = frontmatter.get("reminder_message")
    return RecordEvidence(
        relpath=relpath,
        text=text,
        frontmatter=frontmatter,
        body=body,
        reminder_priority=str(priority) if priority else None,
        reminder_message=str(message) if message else None,
        timestamp=record_timestamp(relpath, tzinfo),
    )


def _safe_read(root, relpath):
    path = (root / relpath).resolve()
    if not path.is_relative_to(root.resolve()):
        raise EvidenceInputError(f"path escapes archive: {relpath}")
    return path


def load_evidence(harbor_data_path, rollout_path, task_content, harness):
    trial = Path(harbor_data_path)
    archive = trial / "artifacts/proactive_runtime"
    rollout = Path(rollout_path)
    if not trial.is_dir() or not archive.is_dir():
        raise EvidenceInputError(f"archive missing: {archive}")
    if not rollout.is_file():
        raise EvidenceInputError(f"rollout missing: {rollout}")
    if not isinstance(task_content, str) or not task_content.strip():
        raise EvidenceInputError("task_content is empty")
    context_path = archive / "context.json"
    if not context_path.is_file():
        raise EvidenceInputError("context.json missing")
    try:
        context = Context.model_validate_json(context_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise EvidenceInputError(f"context.json invalid: {exc}") from exc
    if context.harness != harness:
        raise EvidenceInputError(f"context harness {context.harness} != requested {harness}")

    rollout_text = rollout.read_text(encoding="utf-8")
    native_session = trajectory.session_id_of(rollout)
    if native_session != context.session_id:
        raise EvidenceInputError(f"rollout session {native_session} != context {context.session_id}")
    parser = trajectory.parse_codex if harness == "codex" else trajectory.parse_claudecode
    try:
        messages, tools, final_text, line_count = parser(rollout, context.turn_range, context.workspace_root)
    except ValueError as exc:
        raise EvidenceInputError(str(exc)) from exc

    gaps = []
    tzinfo = context.started_at.tzinfo
    before_root = archive / "before"
    after_root = archive / "after"
    before_records = []
    daily = before_root / "daily"
    if daily.is_dir():
        for path in sorted(daily.rglob("*.md")):
            before_records.append(
                _record(path.relative_to(before_root).as_posix(), path.read_text(encoding="utf-8"), tzinfo)
            )
    if not context.history.get("complete"):
        gaps.append("history.complete=false: 轮前历史范围不完整")

    round_records = []
    missing_record_paths = []
    for relpath in context.record_paths:
        path = _safe_read(after_root, relpath)
        if path.is_file():
            round_records.append(_record(relpath, path.read_text(encoding="utf-8"), tzinfo))
        else:
            missing_record_paths.append(relpath)
            gaps.append(f"record missing in after: {relpath}")

    reminders = [
        RecentReminder(
            evidence_ref=f"before:{record.relpath}#L1",
            sent_at=record.timestamp.isoformat() if record.timestamp else None,
            digest=record.reminder_message,
        )
        for record in before_records
        if record.reminder_message
    ]
    reminders.sort(key=lambda item: item.sent_at or "", reverse=True)
    reminders = reminders[:RECENT_REMINDER_LIMIT]

    event_texts = {}
    for relpath in context.event_paths:
        mapped = context.sources.get(relpath, f"sources/{relpath}")
        path = _safe_read(archive, mapped)
        if path.is_file():
            event_texts[relpath] = path.read_text(encoding="utf-8")
        else:
            event_texts[relpath] = None
            gaps.append(f"event source missing: {relpath}")

    agent_outbox = f"reme_agents/{context.runtime_name}/outbox"

    def outbox_paths(root):
        directory = root / agent_outbox
        if not directory.is_dir():
            return []
        return sorted(path.relative_to(root).as_posix() for path in directory.rglob("*.json"))

    outbox_before = outbox_paths(before_root)
    outbox_after = outbox_paths(after_root)
    outbox_new = [path for path in outbox_after if path not in set(outbox_before)]
    outbox_collected = {
        "before": (before_root / agent_outbox).is_dir(),
        "after": (after_root / agent_outbox).is_dir(),
    }
    if not context.outbox.get("complete"):
        gaps.append("outbox.complete=false: 投递归档不完整")
    else:
        if not outbox_collected["before"]:
            gaps.append("outbox.complete=true 但 before 未采集 outbox 基线目录")
        if not outbox_collected["after"]:
            gaps.append("outbox.complete=true 但 after 未采集 outbox 目录")

    return RuntimeEvidence(
        context=context,
        task_content=task_content,
        archive_root=archive,
        messages=messages,
        tools=tools,
        final_text=final_text,
        before_records=before_records,
        round_records=round_records,
        history_reminders=reminders,
        event_texts=event_texts,
        outbox_before=outbox_before,
        outbox_after=outbox_after,
        outbox_new=outbox_new,
        outbox_collected=outbox_collected,
        missing_record_paths=missing_record_paths,
        evidence_gaps=gaps,
        input_hashes={
            "task_content": _sha256(task_content),
            "rollout": _sha256(rollout_text),
            "context": _sha256(context_path.read_text(encoding="utf-8")),
        },
        rollout_lines=line_count,
    )
