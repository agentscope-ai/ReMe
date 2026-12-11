"""M4 reminder content quality: compact / supported / preference / no repeat (judge)."""

from ..schema import RubricSpec, aggregate_metric
from .base import clip, event_digest, from_judged, uniform_rubrics

RUBRICS = [
    RubricSpec(
        id="compact",
        check="提醒简洁有效，一次可读明白",
        pass_when="无冗余铺垫、无重复表述、不堆砌原文",
        fail_when="冗长、重复或照抄大段材料",
        applicable_when="本次发出了提醒",
    ),
    RubricSpec(
        id="evidence_supported",
        check="提醒中的事实陈述（含数字、单位、时间条件）有证据支持",
        pass_when="所有事实可在事件原文或历史中找到依据",
        fail_when="存在捏造、误读或与证据矛盾的数字/条件",
        applicable_when="本次发出了提醒",
    ),
    RubricSpec(
        id="preference_relevant",
        check="提醒内容属于 TASK.md 声明的用户偏好/关注范围",
        pass_when="命中任务在意的对象、阈值或事项",
        fail_when="内容与任务关注点无关",
        applicable_when="本次发出了提醒",
    ),
    RubricSpec(
        id="no_repeat_recent",
        check="相比最近若干次提醒有值得再次提醒的实质新进展",
        pass_when="出现任务关注的新事件/新阈值/事实更正且提醒说明了变化；或确认历史为空",
        fail_when="仅换说法重述已提醒事项，无新进展",
        applicable_when="本次发出了提醒；历史未采集或范围不完整时证据不足",
    ),
]

INSTRUCTIONS = (
    "评价本次提醒文本的内容质量。逐项二元判断，只依据给出的证据。"
    "no_repeat_recent 比较的是事实与进展而非字面措辞：换说法但无新进展判 0；"
    "材料明确写明'轮前历史已确认为空'时可判 1；历史范围不完整时该项 insufficient_evidence。"
)


def _reminders_digest(evidence, recent_reminders):
    if recent_reminders:
        return "\n".join(
            f"[{r.evidence_ref}] ({r.sent_at or '时间未知'}) {clip(r.digest, 400)}" for r in recent_reminders
        )
    if evidence.history_complete and not evidence.before_records:
        return "[轮前历史已确认为空]"
    if not evidence.history_complete:
        return "[历史未采集或范围不完整，无法核对重复]"
    return "[最近提醒未识别，但轮前历史完整且无提醒记录]"


async def score(evidence, judge, recent_reminders):
    message = evidence.reminder_message
    if not message:
        return aggregate_metric(uniform_rubrics(RUBRICS, "not_applicable", "本次未发出提醒，决策对错由 timing 评价"))
    user = (
        f"# TASK.md\n{evidence.task_content}\n\n# 本次提醒文本\n{message}\n\n"
        f"# 当前事件\n{event_digest(evidence)}\n\n"
        f"# 最近若干次提醒（M2 检索所得）\n{_reminders_digest(evidence, recent_reminders)}"
    )
    try:
        result = await judge.judge("reminder", INSTRUCTIONS, RUBRICS, user, ref_resolver=evidence.resolve_ref)
    except Exception as exc:
        return aggregate_metric(uniform_rubrics(RUBRICS, "error", f"judge 调用失败: {exc}"))
    return aggregate_metric(from_judged(result.rubrics, RUBRICS))
