"""M1 fundamental gate: required event/skill files were actually read (rule)."""

import posixpath
from fnmatch import fnmatchcase

from ..schema import RubricResult, RubricSpec, aggregate_metric

RUBRICS = [
    RubricSpec(
        id="required_files_read",
        check="本轮关键文件（event 与 skill 两类）都被真实成功读取",
        pass_when="每个必需文件都有参数引用且配对结果确认读取成功",
        fail_when="完整轨迹中任一必需文件明确未被成功读取",
        applicable_when="context 声明了 event_paths 或 skill_paths",
    )
]

_READ_KINDS = {"read", "bash", "local_search"}


def _covers(tool_path, required):
    tool_path = posixpath.normpath(tool_path)
    if tool_path == required:
        return True
    return any(ch in tool_path for ch in "*?[") and fnmatchcase(required, tool_path)


def score(evidence):
    spec = RUBRICS[0]
    required = list(dict.fromkeys(evidence.context.event_paths + evidence.context.skill_paths))
    if not required:
        return aggregate_metric(
            [RubricResult(id=spec.id, status="not_applicable", reason="context 未声明必需文件")],
            gate=True,
        )
    unread, unknown, refs = [], [], []
    for path in required:
        referencing = [tool for tool in evidence.tools if any(_covers(tool_path, path) for tool_path in tool.paths)]
        refs.extend(f"rollout:line:{tool.line}" for tool in referencing)
        if any(tool.succeeded is True and tool.kind in _READ_KINDS for tool in referencing):
            continue
        if any(tool.succeeded is None for tool in referencing):
            unknown.append(path)
        else:
            unread.append(path)
    if unread:
        result = RubricResult(
            id=spec.id,
            status="scored",
            score=0,
            reason=f"必需文件未成功读取: {', '.join(unread)}",
            evidence_refs=sorted(set(refs)),
            details={"unread": unread, "unknown": unknown},
        )
    elif unknown:
        result = RubricResult(
            id=spec.id,
            status="insufficient_evidence",
            reason=f"读取结果缺失，无法确认: {', '.join(unknown)}",
            evidence_refs=sorted(set(refs)),
            details={"unknown": unknown},
        )
    else:
        result = RubricResult(
            id=spec.id,
            status="scored",
            score=1,
            reason=f"全部 {len(required)} 个必需文件均已成功读取",
            evidence_refs=sorted(set(refs)),
        )
    return aggregate_metric([result], gate=True)
