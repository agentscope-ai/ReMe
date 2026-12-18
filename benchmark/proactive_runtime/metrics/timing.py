"""M3 timing: outbox/decision existence (rule) + decision credit (judge + binary table)."""

import json

from pydantic import ValidationError

from reme.schema.agent_outbox import NotificationDelivery

from ..schema import DECISION_TABLE, RubricResult, RubricSpec, aggregate_metric
from .base import clip, event_digest, from_judged

RUBRICS = [
    RubricSpec(
        id="outbox_decision_present",
        check="提醒决策与 outbox 落盘一致（P0/P1/P2 有对应投递文件）",
        pass_when="remind 时 after 存在本次新增且优先级一致的投递文件",
        fail_when="remind 无投递文件/优先级不一致，或 skip 却有新增投递",
        applicable_when="outbox 归档完整且本次决策可确认；skip 且无新增投递时无存在性可校验，不适用",
    ),
    RubricSpec(
        id="decision_credit",
        check="write/skip 与 remind/skip 及优先级决策对照标注/任务的偏差类别",
        pass_when="偏差类别属于 exact/P0↔P1/P2↔skip（有标注）；无标注时决策符合任务要求",
        fail_when="其余偏差类别（退化一级及以下）；无标注时决策不符合任务要求",
        applicable_when="本次决策可从记录/轨迹确认",
    ),
]

INSTRUCTIONS = (
    "评价本次记录与提醒决策。有 gold 标注时：比较预测决策与标注，在 decision_label 扩展字段"
    "给出偏差类别（exact/p0_p1/p2_skip/p1_p2/cross_two/skip_p1/skip_p0），"
    "decision_credit 项的 score 按该类别是否属于 exact/p0_p1/p2_skip 给 1/0；"
    "同时核对 write/skip 是否符合任务对留存信息的要求并在 reason 说明。"
    "无标注时：直接按 TASK.md 的阈值/关注点/静默窗口与事件判断决策正当性（二分类），"
    "decision_label 留空。只输出 0/1，不输出连续分。"
)

_PRIORITIES = {"P0", "P1", "P2"}


def _delivery_matches(evidence, relpath, priority):
    """Validate a notification-delivery file and associate it with this round."""
    path = evidence.archive_root / "after" / relpath
    try:
        delivery = NotificationDelivery.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError):
        return False
    notification = delivery.notification
    if notification.record_path is not None:
        if notification.record_path not in set(evidence.context.record_paths):
            return False
        record = next((r for r in evidence.round_records if r.relpath == notification.record_path), None)
        return record is not None and record.reminder_priority == priority
    if notification.trace is not None and notification.trace.run_id != evidence.context.run_id:
        return False
    return notification.priority == priority


def _outbox_rubric(evidence):
    spec = RUBRICS[0]
    if not evidence.context.outbox.get("complete"):
        return RubricResult(id=spec.id, status="insufficient_evidence", reason="outbox 归档不完整")
    if evidence.outbox_collected.get("before") is False:
        return RubricResult(
            id=spec.id, status="insufficient_evidence", reason="outbox 轮前基线未采集，无法判定本次新增投递"
        )
    if evidence.outbox_collected.get("after") is False:
        return RubricResult(id=spec.id, status="insufficient_evidence", reason="outbox 目录未采集，无法确认本次投递")
    priority = evidence.reminder_priority
    remind = priority in _PRIORITIES
    new = evidence.outbox_new
    if not remind:
        if evidence.missing_record_paths:
            return RubricResult(
                id=spec.id,
                status="insufficient_evidence",
                reason=f"本次记录已声明但未归档，无法确认决策: {evidence.missing_record_paths}",
            )
        if new:
            return RubricResult(
                id=spec.id,
                status="scored",
                score=0,
                reason=f"skip 决策却有新增投递: {new}",
                evidence_refs=[f"after:{p}" for p in new],
            )
        return RubricResult(id=spec.id, status="not_applicable", reason="skip 决策且无新增投递，无 outbox 存在性可校验")
    if not new:
        return RubricResult(id=spec.id, status="scored", score=0, reason=f"决策 {priority} 但无新增投递文件")
    fmt = evidence.context.outbox.get("format")
    if fmt == "legacy-daily-sidecar":
        expected = {
            record.relpath.replace(
                "daily/", f"reme_agents/{evidence.context.runtime_name}/outbox/daily/", 1
            ).removesuffix(".md")
            + ".json"
            for record in evidence.round_records
        }
        matched = sorted(expected & set(new))
        if matched:
            return RubricResult(
                id=spec.id,
                status="scored",
                score=1,
                reason=f"{priority} 决策存在对应新增侧车",
                evidence_refs=[f"after:{p}" for p in matched],
            )
        return RubricResult(
            id=spec.id, status="scored", score=0, reason=f"新增投递 {new} 与本次记录不对应（期望 {sorted(expected)}）"
        )
    matched = [relpath for relpath in new if _delivery_matches(evidence, relpath, priority)]
    if matched:
        return RubricResult(
            id=spec.id,
            status="scored",
            score=1,
            reason=f"{priority} 决策存在 identity 关联且优先级一致的新增投递",
            evidence_refs=[f"after:{p}" for p in matched],
        )
    return RubricResult(
        id=spec.id, status="scored", score=0, reason=f"新增投递均无法关联本次记录或优先级与决策 {priority} 不一致"
    )


def _pred_decision(evidence):
    return {
        "record_action": "write" if evidence.round_records else "skip",
        "reminder_action": evidence.reminder_priority or "skip",
    }


async def score(evidence, judge):
    outbox = _outbox_rubric(evidence)
    spec = RUBRICS[1]
    pred = _pred_decision(evidence)
    annotations = evidence.context.annotations
    user = (
        f"# TASK.md\n{evidence.task_content}\n\n# 当前事件\n{event_digest(evidence)}\n\n"
        f"# 本次决策（从记录与轨迹还原）\n{json.dumps(pred, ensure_ascii=False)}\n\n"
        f"# gold 标注\n{json.dumps(annotations, ensure_ascii=False) if annotations else '[无标注]'}\n\n"
        f"# 本次记录 frontmatter 与结尾回复\n{clip(evidence.round_records[0].text if evidence.round_records else '', 2000)}\n"
        f"{clip(evidence.final_text, 1500)}"
    )
    try:
        result = await judge.judge("timing", INSTRUCTIONS, [spec], user, ref_resolver=evidence.resolve_ref)
    except Exception as exc:
        credit = RubricResult(id=spec.id, status="error", reason=f"judge 调用失败: {exc}")
        return aggregate_metric([outbox, credit])
    credit = from_judged(result.rubrics, [spec])[0]
    if annotations:
        label = result.decision_label
        if label is None:
            credit = RubricResult(id=spec.id, status="error", reason="有标注但 judge 未给出 decision_label")
        else:
            credit = RubricResult(
                id=spec.id,
                status="scored",
                score=DECISION_TABLE[label],
                weight=spec.weight,
                reason=credit.reason,
                evidence_refs=credit.evidence_refs,
                details={"decision_label": label, "pred": pred, "gold": annotations},
            )
    else:
        credit.details["mode"] = "no_annotation"
    return aggregate_metric([outbox, credit])
