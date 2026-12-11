"""Shared helpers for metric modules (no scoring logic lives here)."""

from ..schema import RubricResult


def clip(text, limit=4000):
    if text is None:
        return ""
    return text if len(text) <= limit else text[:limit] + "\n…[truncated]"


def from_judged(judged, specs):
    weights = {spec.id: spec.weight for spec in specs}
    return [
        RubricResult(
            id=item.id,
            status=item.status,
            score=item.score,
            weight=weights.get(item.id, 1.0),
            reason=item.reason,
            evidence_refs=item.evidence_refs,
        )
        for item in judged
    ]


def uniform_rubrics(specs, status, reason, details=None):
    return [
        RubricResult(
            id=spec.id, status=status, score=None, weight=spec.weight, reason=reason, details=dict(details or {})
        )
        for spec in specs
    ]


def event_digest(evidence, limit=6000):
    parts = []
    for relpath, text in evidence.event_texts.items():
        if text is None:
            parts.append(f"[事件源缺失] {relpath}")
        else:
            parts.append(f"[事件源 {relpath}]\n{clip(text, limit)}")
    return "\n\n".join(parts) or "[无事件源]"


def history_digest(evidence, limit=3000):
    parts = []
    for record in evidence.before_records[-20:]:
        summary = record.reminder_message or record.body[:200]
        parts.append(f"[{record.relpath}] {clip(summary, 300)}")
    text = "\n".join(parts) or "[轮前历史为空]"
    return clip(text, limit)
