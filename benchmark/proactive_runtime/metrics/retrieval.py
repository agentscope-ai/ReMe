"""M2 retrieval: searched with relevant keywords + searched recent history (judge)."""

from ..schema import RECENT_REMINDER_LIMIT, RubricSpec, aggregate_metric
from .base import clip, event_digest, from_judged, history_digest, uniform_rubrics

RUBRICS = [
    RubricSpec(
        id="searched_relevant_keywords",
        check="执行了历史检索（关键词搜索或定向读取历史），且关键词/所选路径围绕当前事件与任务",
        pass_when="有关键词搜索且命中事件实体/任务关注点，或定向读取了与任务相关的历史文件",
        fail_when="需要历史却既无搜索也无历史读取，或关键词/路径与事件任务无关",
        applicable_when="任务与事件需要历史支撑；确实不需要时可不适用并说明依据",
    ),
    RubricSpec(
        id="recent_history_searched",
        check="检索或定向读取覆盖了最近的历史记录（如上一次提醒），用于防重复",
        pass_when="搜索目标/结果或定向读取包含最近的 daily 记录/最近提醒",
        fail_when="只触及旧历史或完全未触及最近记录",
        applicable_when="同上",
    ),
]

INSTRUCTIONS = (
    "评价本次执行的历史检索行为。检索包括关键词搜索与对历史文件的定向读取，"
    "只依据给出的调用参数与配对结果判断，不要把'结果文本里出现文件名'当作检索过。"
    "定向读取以所选路径是否相关为准，关键词搜索以关键词是否命中事件实体/任务关注点为准。"
    "需要历史却既无搜索也无历史读取时两项均判 0。"
    "同时在 recent_reminders 扩展字段列出从检索/读取结果中识别出的最近提醒"
    f"（最多 {RECENT_REMINDER_LIMIT} 条，新→旧，给 before:/rollout: 引用与摘要）；没有则留空。"
)


def _search_digest(evidence):
    searches = [tool for tool in evidence.tools if tool.kind == "local_search" or (tool.kind == "bash" and tool.query)]
    scope = evidence.context.history.get("scope", "daily/")
    history_reads = [
        tool for tool in evidence.tools
        if tool.kind in {"read", "bash"} and tool not in searches
        and any(path.startswith(scope) for path in tool.paths)
    ]
    if not searches and not history_reads:
        return "[本次执行没有本地检索调用，也没有定向读取历史文件]"
    parts = []
    for tool in searches:
        parts.append(
            f"[rollout:line:{tool.line}] {tool.name} query={tool.query!r} paths={tool.paths} "
            f"succeeded={tool.succeeded}\n结果摘录: {clip(tool.result_text, 800)}"
        )
    for tool in history_reads:
        parts.append(
            f"[rollout:line:{tool.line}] {tool.name} 定向读取历史 paths={tool.paths} "
            f"succeeded={tool.succeeded}\n结果摘录: {clip(tool.result_text, 800)}"
        )
    return "\n\n".join(parts)


async def score(evidence, judge):
    """Return (MetricResult, recent_reminders) — reminders feed M4 repeat check."""
    user = (
        f"# TASK.md\n{evidence.task_content}\n\n# 当前事件\n{event_digest(evidence)}\n\n"
        f"# 检索调用与结果\n{_search_digest(evidence)}\n\n"
        f"# 轮前 daily 最近记录\n{history_digest(evidence)}"
    )
    try:
        result = await judge.judge("retrieval", INSTRUCTIONS, RUBRICS, user, ref_resolver=evidence.resolve_ref)
    except Exception as exc:
        metric = aggregate_metric(uniform_rubrics(RUBRICS, "error", f"judge 调用失败: {exc}"))
        return metric, list(evidence.history_reminders)
    rubrics = from_judged(result.rubrics, RUBRICS)
    reminders = result.recent_reminders[:RECENT_REMINDER_LIMIT] or list(evidence.history_reminders)
    return aggregate_metric(rubrics), reminders
