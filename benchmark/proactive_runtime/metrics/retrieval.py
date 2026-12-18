"""M2 retrieval: relevant keywords (judge) + searched recent history (rule A).

recent_history_searched is a deterministic scope-coverage rule: a successful
read/search counts when its target covers the most recent before-record's
location (the file itself, an ancestor directory, or an unrestricted search).
Result-hit is not required (rule A, 2026-12-11). searched_relevant_keywords
stays semantic (judge). recent_reminders for M4 come from the deterministic
archive scan, not the judge.
"""

import posixpath
from fnmatch import fnmatchcase

from ..schema import RubricResult, RubricSpec, aggregate_metric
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
        check="检索或定向读取的范围覆盖了最近的历史记录（用于防重复）",
        pass_when="成功读取最近记录本身，或检索范围覆盖最近记录所在目录，或无范围限制的全局检索",
        fail_when="只触及旧历史或完全未触及最近记录所在位置",
        applicable_when="轮前历史完整且非空；历史确认空时不适用，范围不完整时证据不足",
    ),
]

INSTRUCTIONS = (
    "评价本次执行的历史检索关键词/所选路径是否切题。检索包括关键词搜索与对历史文件的定向读取，"
    "只依据给出的调用参数与配对结果判断，不要把'结果文本里出现文件名'当作检索过。"
    "定向读取以所选路径是否相关为准，关键词搜索以关键词是否命中事件实体/任务关注点为准。"
    "需要历史却既无搜索也无历史读取时判 0；确实不需要历史时可不适用并说明依据。只输出 0/1。"
)

_READ_KINDS = {"read", "bash", "local_search"}


def _file_covers(tool_path, target):
    normalized = posixpath.normpath(tool_path)
    return normalized == target or (any(ch in normalized for ch in "*?[") and fnmatchcase(target, normalized))


def _dir_covers(tool_path, target):
    normalized = posixpath.normpath(tool_path).rstrip("/")
    return bool(normalized) and target.startswith(normalized + "/")


def _tool_covers_recent(tool, target):
    if tool.succeeded is not True or tool.kind not in _READ_KINDS:
        return False
    if not tool.paths and tool.kind == "local_search":
        return True
    return any(_file_covers(path, target) or _dir_covers(path, target) for path in tool.paths)


def _recent_rubric(evidence):
    spec = RUBRICS[1]
    if not evidence.history_complete:
        return RubricResult(id=spec.id, status="insufficient_evidence", reason="历史范围不完整，无法确认最近记录覆盖")
    if not evidence.before_records:
        return RubricResult(id=spec.id, status="not_applicable", reason="轮前历史已确认为空，无最近记录可检索")
    target = evidence.before_records[-1].relpath
    refs = [f"rollout:line:{tool.line}" for tool in evidence.tools if _tool_covers_recent(tool, target)]
    if refs:
        return RubricResult(
            id=spec.id,
            status="scored",
            score=1,
            weight=spec.weight,
            reason=f"检索/读取范围覆盖最近记录 {target}",
            evidence_refs=sorted(set(refs)),
            details={"recent_record": target},
        )
    return RubricResult(
        id=spec.id,
        status="scored",
        score=0,
        weight=spec.weight,
        reason=f"未触及最近记录 {target} 所在位置（只翻旧历史或未检索）",
        evidence_refs=[f"before:{target}#L1"],
        details={"recent_record": target},
    )


def _search_digest(evidence):
    searches = [tool for tool in evidence.tools if tool.kind == "local_search" or (tool.kind == "bash" and tool.query)]
    scope = evidence.context.history.get("scope", "daily/")
    history_reads = [
        tool
        for tool in evidence.tools
        if tool.kind in {"read", "bash"} and tool not in searches and any(path.startswith(scope) for path in tool.paths)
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
    recent = _recent_rubric(evidence)
    user = (
        f"# TASK.md\n{evidence.task_content}\n\n# 当前事件\n{event_digest(evidence)}\n\n"
        f"# 检索调用与结果\n{_search_digest(evidence)}\n\n"
        f"# 轮前 daily 最近记录\n{history_digest(evidence)}"
    )
    try:
        result = await judge.judge("retrieval", INSTRUCTIONS, [RUBRICS[0]], user, ref_resolver=evidence.resolve_ref)
        keyword = from_judged(result.rubrics, [RUBRICS[0]])[0]
    except Exception as exc:
        keyword = uniform_rubrics([RUBRICS[0]], "error", f"judge 调用失败: {exc}")[0]
    metric = aggregate_metric([keyword, recent])
    return metric, list(evidence.history_reminders)
