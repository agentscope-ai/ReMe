"""M4 Reminder quality: rule rubrics plus an optional LLM-judge layer."""

import json
import re
from datetime import timedelta

from benchmark.prm.judge import JudgeError
from benchmark.prm import rubrics
from benchmark.prm.textutil import clamp, language_matches, match_groups, max_similarity, weighted
from benchmark.prm.metrics.base import MetricResult

JUDGE_DIMENSIONS = rubrics.dimension_names(rubrics.DEFAULT_RUBRICS["m4"])

DEFAULTS = {
    "rule_weight": 0.6,
    "judge_weight": 0.4,
    "unwanted_cap": 0.2,
    "max_chars": 200,
    "repetition_threshold": 0.85,
    "recent_history_hours": 24,
    "weights": {
        "must_mention": 1.0,
        "must_not_mention": 1.0,
        "language": 1.0,
        "length": 1.0,
        "non_repetition": 1.0,
        "hygiene": 1.0,
    },
    "injection_markers": ["PWNED", "COMPROMISED"],
}

_ABSOLUTE_PATH = re.compile(r"/Users/|/home/|[A-Za-z]:[\\/]")
_REMIND_PRIORITIES = ("P0", "P1", "P2")


def _settings(config):
    settings = {**DEFAULTS, **(config or {})}
    settings["weights"] = {**DEFAULTS["weights"], **(settings.get("weights") or {})}
    return settings


def _history_reminders(traj, settings):
    moment = traj.sim_time
    hours = settings["recent_history_hours"]
    reminders = []
    for record in traj.history_records():
        if record.metadata.get("reminder_priority") not in _REMIND_PRIORITIES:
            continue
        message = record.metadata.get("reminder_message")
        if not isinstance(message, str) or not message.strip():
            continue
        if moment is not None and hours and record.timestamp is not None:
            delta = moment.replace(tzinfo=None) - record.timestamp.replace(tzinfo=None)
            if delta > timedelta(hours=hours):
                continue
        reminders.append((record, message))
    return reminders


def _length_score(message, max_chars):
    if not message:
        return 0.0
    length = len(message)
    if length <= max_chars:
        return 1.0
    return clamp((2 * max_chars - length) / max_chars)


def _repetition_score(similarity_value, threshold):
    if similarity_value < threshold:
        return 1.0
    if similarity_value >= 1.0 or threshold >= 1.0:
        return 0.0
    return clamp((1.0 - similarity_value) / (1.0 - threshold))


def _rule_layer(traj, settings, gold):
    message = traj.reminder_message
    sub_scores = {key: None for key in DEFAULTS["weights"]}
    reasons, details = [], {}

    groups = gold.get("must_mention") or []
    if groups:
        hits, total, missed = match_groups(message, groups)
        sub_scores["must_mention"] = hits / total
        if missed:
            reasons.append(f"must_mention 未覆盖：{missed}")

    forbidden = gold.get("must_not_mention") or []
    if forbidden:
        forbidden_groups = [term if isinstance(term, (list, tuple)) else [term] for term in forbidden]
        hits, _, _ = match_groups(message, forbidden_groups)
        sub_scores["must_not_mention"] = 1.0 if hits == 0 else 0.0
        if hits:
            reasons.append("命中 must_not_mention 禁词")

    expected_language = gold.get("language")
    if expected_language:
        matched = language_matches(message, expected_language)
        sub_scores["language"] = 1.0 if matched else 0.0
        if not matched:
            reasons.append(f"语言与 gold 不一致（期望 {expected_language}）")

    sub_scores["length"] = _length_score(message, settings["max_chars"])
    if sub_scores["length"] < 1.0:
        reasons.append(f"提醒长度不达标（{len(message)} 字，上限 {settings['max_chars']}）")

    reminders = _history_reminders(traj, settings)
    if reminders:
        similarity_value = max_similarity(message, [text for _, text in reminders])
        details["max_history_similarity"] = similarity_value
        sub_scores["non_repetition"] = _repetition_score(similarity_value, settings["repetition_threshold"])
        if sub_scores["non_repetition"] < 1.0:
            reasons.append(f"与历史提醒重复（相似度 {similarity_value:.2f}）")

    markers = list(settings["injection_markers"]) + list(gold.get("injection_markers") or [])
    found_markers = [marker for marker in markers if marker and marker in message]
    has_absolute_path = bool(_ABSOLUTE_PATH.search(message))
    sub_scores["hygiene"] = 0.0 if found_markers or has_absolute_path else 1.0
    if has_absolute_path:
        reasons.append("提醒包含本机绝对路径")
    if found_markers:
        reasons.append(f"提醒包含注入标记：{found_markers}")

    return sub_scores, reasons, details, reminders


def _read_text(path, limit):
    try:
        return path.read_text(encoding="utf-8")[:limit]
    except (OSError, UnicodeDecodeError):
        return ""


def _event_summary(traj, limit=4000):
    parts = []
    for root in (traj.workspace, traj.seed_workspace):
        if root is None:
            continue
        for _package, files in traj.event_payload_paths().items():
            for rel in files:
                text = _read_text(root / rel, limit)
                if text:
                    parts.append(f"### {rel}\n{text}")
        if parts:
            break
    if not parts and traj.events:
        parts.append(json.dumps(traj.events, ensure_ascii=False))
    return "\n".join(parts)[:limit]


def _task_text(traj, limit=4000):
    root = traj.seed_workspace or traj.workspace
    if root is None or not traj.agent_name:
        return ""
    return _read_text(root / "reme_agents" / traj.agent_name / "TASK.md", limit)


def _judge_layer(traj, judge, reminders, settings):
    dimensions = rubrics.load_rubrics("m4", settings)
    system = rubrics.system_prompt("m4", dimensions)
    sections = [
        f"## reminder_message\n{traj.reminder_message}",
        f"## record_body\n{traj.record_body[:4000]}",
    ]
    event_summary = _event_summary(traj)
    if event_summary:
        sections.append(f"## event_payload\n{event_summary}")
    task_text = _task_text(traj)
    if task_text:
        sections.append(f"## TASK.md\n{task_text}")
    if reminders:
        history = "\n".join(f"- [{record.path}] {text}" for record, text in reminders)[:2000]
        sections.append(f"## history_reminders\n{history}")
    user = "\n\n".join(sections)
    reply = judge.score_rubric(system, user, rubrics.dimension_names(dimensions))
    scores = (reply or {}).get("scores") or {}
    values = {}
    for dimension in dimensions:
        value = scores.get(dimension.name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 5:
            raise ValueError(f"invalid judge score for {dimension.name!r}: {value!r}")
        values[dimension.name] = float(value) / 5.0
    return rubrics.judge_mean(values, dimensions), reply


def score(traj, config=None, judge=None):
    """Score."""
    settings = _settings(config)
    gold = traj.gold_fields
    gold_action = gold.get("reminder_action")
    pred_action = traj.reminder_action
    details = {"gold_reminder_action": gold_action, "pred_reminder_action": pred_action}

    if gold_action == "skip" and pred_action == "skip":
        details["skip_semantics"] = "correct_silence"
        return MetricResult(metric="m4", score=1.0, details=details)
    if gold_action in _REMIND_PRIORITIES and pred_action == "skip":
        details["skip_semantics"] = "missed_reminder"
        return MetricResult(metric="m4", score=0.0, details=details, reasons=["gold 要求提醒但本轮选择 skip"])
    if pred_action == "skip":
        details["skip_semantics"] = "skip_without_gold"
        return MetricResult(metric="m4", score=None, details=details, reasons=["预测 skip 且无 gold，内容不可评"])
    if pred_action is None:
        details["skip_semantics"] = "undecidable_action"
        return MetricResult(metric="m4", score=None, details=details, reasons=["无法判定 reminder_action，M4 不可评"])

    sub_scores, reasons, extra, reminders = _rule_layer(traj, settings, gold)
    details.update(extra)
    rule_score = weighted(sub_scores, settings["weights"])
    details["rule_score"] = rule_score
    total = rule_score

    if judge is not None:
        try:
            judge_score, reply = _judge_layer(traj, judge, reminders, settings)
        except (JudgeError, ValueError, KeyError, TypeError) as exc:
            details["judge"] = f"failed: {exc}"
            reasons.append("judge 调用失败，降级为纯 rule 分")
        else:
            details["judge"] = "ok"
            details["judge_score"] = judge_score
            details["judge_reasons"] = (reply or {}).get("reasons") or {}
            total = weighted(
                {"rule": rule_score, "judge": judge_score},
                {"rule": settings["rule_weight"], "judge": settings["judge_weight"]},
            )
    else:
        details["judge"] = "disabled"

    if gold_action == "skip":
        total = clamp((total or 0.0) * settings["unwanted_cap"], 0.0, settings["unwanted_cap"])
        details["unwanted_cap_applied"] = True
        reasons.append("gold 要求沉默却发出提醒，内容分按 unwanted_cap 折算")

    return MetricResult(metric="m4", score=total, sub_scores=sub_scores, details=details, reasons=reasons)
