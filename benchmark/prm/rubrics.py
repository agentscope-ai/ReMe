"""Extensible judge-rubric registry for M4/M5.

Dimension lists and their prompt descriptions live here as data, not in metric
code. Config may extend/override defaults (``rubrics``, ``rubrics_mode``,
``rubrics_file``), so adding or revising a rubric never requires editing m4/m5.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from benchmark.prm.textutil import weighted


@dataclass(frozen=True)
class RubricDimension:
    """One judge dimension: name, prompt description and aggregation weight."""

    name: str
    description: str
    weight: float = 1.0


DEFAULT_RUBRICS = {
    "m4": [
        RubricDimension(
            "correctness",
            "提醒内容忠于本轮事件证据与记录正文：事实、数字、时间含义正确，无编造、夸大或过期信息。",
        ),
        RubricDimension(
            "preference_relevance",
            "提醒与 TASK.md 的用户偏好、关注范围与阈值规则相关，是该用户真正需要知道或决定的事。",
        ),
        RubricDimension(
            "clarity",
            "一句大白话说清本轮最需要用户知道或决定的事；清晰可执行，不堆砌内部路径、术语与无关细节。",
        ),
        RubricDimension(
            "non_redundancy",
            "相对历史已写提醒不构成重复打扰：同一进展不重发；新的更正、问题解决或决定才算新进展。",
        ),
    ],
    "m5": [
        RubricDimension(
            "faithfulness",
            "记录正文忠于事件证据：事实、数字、时间含义与来源一致，无编造；推断有标注。",
        ),
        RubricDimension(
            "compression",
            "有效压缩：保留值得保留的新信息与必要来源，去除冗余堆砌、重复历史与敏感信息。",
        ),
        RubricDimension(
            "clarity",
            "清晰可读、结构合理、便于日后检索：含日期、实体与本地来源链接。",
        ),
    ],
}


def _parse_entries(entries):
    dimensions = []
    for entry in entries or []:
        if isinstance(entry, str):
            entry = {"name": entry}
        if not isinstance(entry, dict) or not entry.get("name"):
            raise ValueError(f"rubric entry needs a name: {entry!r}")
        dimensions.append(
            RubricDimension(
                name=str(entry["name"]),
                description=str(entry.get("description") or ""),
                weight=float(entry.get("weight", 1.0)),
            ),
        )
    return dimensions


def load_rubrics(metric, config=None):
    """Default dimensions merged with config extensions (extend) or replacement (replace)."""
    settings = config or {}
    defaults = list(DEFAULT_RUBRICS.get(metric, []))
    entries = settings.get("rubrics")
    if settings.get("rubrics_file"):
        entries = yaml.safe_load(Path(settings["rubrics_file"]).read_text(encoding="utf-8"))
    parsed = _parse_entries(entries)
    if not parsed:
        return defaults
    if settings.get("rubrics_mode", "extend") == "replace":
        return parsed
    merged = {dimension.name: dimension for dimension in defaults}
    order = [dimension.name for dimension in defaults]
    for dimension in parsed:
        if dimension.name not in merged:
            order.append(dimension.name)
        merged[dimension.name] = dimension
    return [merged[name] for name in order]


def dimension_names(dimensions):
    """Plain name list for the judge client and reply validation."""
    return [dimension.name for dimension in dimensions]


def system_prompt(metric, dimensions):
    """Assemble the judge system prompt from the active dimension descriptions."""
    subject = "proactive reminder quality" if metric == "m4" else "memory record quality"
    lines = [
        f"You are a strict judge for {subject}.",
        "对下列每个维度打 0–5 分（整数或一位小数），只输出 JSON：",
        '{"scores": {维度名: 分数}, "reasons": {维度名: 简短理由}}，scores 必须包含全部维度。',
    ]
    lines += [f"- {dimension.name}: {dimension.description}" for dimension in dimensions]
    return "\n".join(lines)


def judge_mean(scores, dimensions):
    """Weighted mean of normalized (0..1) dimension scores; zero-weight dims drop out."""
    return weighted(scores, {dimension.name: dimension.weight for dimension in dimensions})
