"""M5 memory record quality: compact / facts_supported (judge) + valid_links (rule bonus)."""

import re
import os
from pathlib import Path

from ..schema import LINK_BONUS, RubricResult, RubricSpec, aggregate_metric
from .base import clip, event_digest, from_judged, history_digest, uniform_rubrics

RUBRICS = [
    RubricSpec(
        id="compact",
        check="记录有效压缩，保留关键事实",
        pass_when="不无用复制大段原文、不重复既有记录",
        fail_when="照抄原文或复述已有记录凑篇幅",
        applicable_when="本次写出了记录",
    ),
    RubricSpec(
        id="facts_supported",
        check="记录事实与事件/历史一致，任务要求保留的重要事实无遗漏",
        pass_when="事实有依据且关键事实齐全",
        fail_when="捏造、误读或遗漏任务要求保留的本轮重要事实",
        applicable_when="本次写出了记录",
    ),
    RubricSpec(
        id="valid_links",
        check="记录本地链接合理：全部可解析、指向相关归档资源、无重复凑数",
        pass_when="至少 1 条链接且全部有效、目标属于事件源或轮前历史、无重复",
        fail_when="无链接、坏链、指向无关文件或重复堆砌",
        applicable_when="本次写出了记录；链接指向未归档文件时证据不足",
    ),
]

INSTRUCTIONS = (
    "评价本次 daily 记录正文的质量。逐项二元判断，只依据给出的证据。"
    "compact 看有效压缩而非字数；facts_supported 核对事件原文与任务要求保留的事实。"
)

_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def _links_rubric(evidence):
    spec = RUBRICS[2]
    record = evidence.round_records[0]
    links = _LINK.findall(record.body)
    local = [link for link in links if not link.startswith(("http://", "https://", "#", "mailto:"))]
    if not local:
        return RubricResult(id=spec.id, status="scored", score=0, weight=spec.weight, reason="记录没有本地链接")
    relevant = set(evidence.context.event_paths) | {r.relpath for r in evidence.before_records}
    seen, unarchived, invalid = set(), [], []
    record_dir = Path(record.relpath).parent
    for link in local:
        target = os.path.normpath((record_dir / link.split("#", 1)[0]).as_posix())
        if target in seen:
            invalid.append(f"重复链接 {link}")
            continue
        seen.add(target)
        exists = (evidence.archive_root / "after" / target).exists() or (
            evidence.archive_root / "sources" / target
        ).exists()
        if not exists:
            unarchived.append(target)
        elif target not in relevant:
            invalid.append(f"无关目标 {target}")
    if invalid:
        return RubricResult(
            id=spec.id,
            status="scored",
            score=0,
            weight=spec.weight,
            reason="; ".join(invalid),
            details={"bonus": LINK_BONUS},
        )
    if unarchived:
        return RubricResult(
            id=spec.id,
            status="insufficient_evidence",
            weight=spec.weight,
            reason=f"链接指向未归档文件: {unarchived}",
            details={"bonus": LINK_BONUS},
        )
    return RubricResult(
        id=spec.id,
        status="scored",
        score=1,
        weight=spec.weight,
        reason=f"{len(seen)} 条链接全部有效且相关",
        evidence_refs=[f"after:{t}" for t in sorted(seen)],
        details={"bonus": LINK_BONUS},
    )


async def score(evidence, judge):
    if not evidence.round_records:
        return aggregate_metric(
            uniform_rubrics(RUBRICS, "not_applicable", "本次未写记录，write/skip 决策由 timing 评价"),
            bonus_id="valid_links",
        )
    links = _links_rubric(evidence)
    record = evidence.round_records[0]
    user = (
        f"# TASK.md\n{evidence.task_content}\n\n# 本次记录\n{clip(record.text, 6000)}\n\n"
        f"# 当前事件\n{event_digest(evidence)}\n\n# 轮前历史摘录\n{history_digest(evidence)}"
    )
    try:
        result = await judge.judge("memory", INSTRUCTIONS, RUBRICS[:2], user, ref_resolver=evidence.resolve_ref)
    except Exception as exc:
        judged = uniform_rubrics(RUBRICS[:2], "error", f"judge 调用失败: {exc}")
        return aggregate_metric(judged + [links], bonus_id="valid_links")
    return aggregate_metric(from_judged(result.rubrics, RUBRICS[:2]) + [links], bonus_id="valid_links")
