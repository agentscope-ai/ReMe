"""M5 memory record quality: link integrity plus summary quality, with an optional judge layer."""

import posixpath
import re
from pathlib import Path

from benchmark.prm.textutil import (
    clamp,
    contains_term,
    language_matches,
    markdown_links,
    match_groups,
    max_similarity,
    weighted,
)
from benchmark.prm.metrics.base import MetricResult
from benchmark.prm import rubrics

DEFAULTS = {
    "weights": {"link_quality": 0.35, "summary_quality": 0.65},
    "link_weights": {"resolution": 0.4, "count_band": 0.3, "expected_links": 0.3},
    "summary_weights": {
        "fact_coverage": 0.3,
        "compression": 0.2,
        "novelty": 0.2,
        "searchability": 0.2,
        "language": 0.1,
    },
    "link_count_band": [1, 10],
    "compression_band": [0.02, 0.8],
    "novelty_threshold": 0.85,
    "rule_weight": 0.6,
    "judge_weight": 0.4,
    "judge_payload_chars": 4000,
}

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
JUDGE_DIMENSIONS = rubrics.dimension_names(rubrics.DEFAULT_RUBRICS["m5"])


def _settings(config):
    settings = {**DEFAULTS, **(config or {})}
    for key in ("weights", "link_weights", "summary_weights"):
        settings[key] = {**DEFAULTS[key], **(config or {}).get(key, {})}
    return settings


def _resolved_links(traj):
    record_dir = posixpath.dirname(traj.record_relpath or "")
    targets = markdown_links(traj.record_body)
    return targets, [posixpath.normpath(posixpath.join(record_dir, target)) for target in targets]


def _link_resolution(traj, resolved):
    if not resolved:
        return None, []
    roots = [root for root in (traj.workspace, traj.seed_workspace, traj.bundle_dir / "changed") if root]
    broken = [rel for rel in resolved if not any((Path(root) / rel).is_file() for root in roots)]
    return (len(resolved) - len(broken)) / len(resolved), broken


def _count_band_score(count, band):
    low, high = band
    if count == 0:
        return 0.0
    if count < low:
        return clamp(1.0 - (low - count) / max(low, 1))
    if count > high:
        return clamp(1.0 - (count - high) / max(high, 1))
    return 1.0


def _expected_links_score(traj, gold, links, resolved):
    expected = gold.get("expected_links") or {}
    checks = {}
    if "min" in expected:
        checks["min"] = len(links) >= expected["min"]
    if expected.get("must_link_source"):
        prefixes = [pkg.rstrip("/") for pkg in traj.event_payload_paths()]
        checks["must_link_source"] = any(
            rel == prefix or rel.startswith(prefix + "/") for rel in resolved for prefix in prefixes
        )
    if expected.get("must_link_history"):
        history_paths = {record.path for record in traj.history_records()}
        checks["must_link_history"] = any(rel in history_paths for rel in resolved)
    if not checks:
        return None, {}
    return sum(checks.values()) / len(checks), checks


def _compression_score(body, payload_chars, band):
    if payload_chars <= 0:
        return None, None
    ratio = len(body) / payload_chars
    low, high = band
    if low <= ratio <= high:
        return 1.0, ratio
    if ratio < low:
        return (clamp(1.0 - (low - ratio) / low) if low > 0 else 0.0), ratio
    return (clamp(1.0 - (ratio - high) / high) if high > 0 else 0.0), ratio


def _novelty_score(body, history_bodies, threshold):
    overlap = max_similarity(body, history_bodies)
    if overlap < threshold:
        return 1.0, overlap
    if threshold >= 1.0:
        return 0.0, overlap
    return clamp((1.0 - overlap) / (1.0 - threshold)), overlap


def _searchability_score(traj, body, gold):
    moment = traj.sim_time
    has_date = bool(_ISO_DATE.search(body)) or (moment is not None and moment.strftime("%Y-%m-%d") in body)
    entities = [
        term
        for group in (gold.get("must_mention") or []) + (gold.get("query_terms") or [])
        for term in (group if isinstance(group, (list, tuple)) else [group])
    ]
    if not entities:
        return (1.0 if has_date else 0.0), has_date, None
    has_entity = any(contains_term(body, term) for term in entities)
    return 0.5 * has_date + 0.5 * has_entity, has_date, has_entity


def _payload_excerpt(traj, limit):
    chunks = []
    for root in (traj.workspace, traj.seed_workspace):
        if root is None:
            continue
        for files in traj.event_payload_paths().values():
            for rel in files:
                try:
                    text = (Path(root) / rel).read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                chunks.append(f"### {rel}\n{text}")
        break
    return "\n\n".join(chunks)[:limit]


def _task_context(traj, limit=1500):
    for message in traj.messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content[:limit]
        if isinstance(content, list):
            text = "\n".join(
                block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
            )
            if text.strip():
                return text[:limit]
    return str(traj.meta.get("task") or "")[:limit]


def _judge_prompts(traj, settings):
    system = rubrics.system_prompt("m5", rubrics.load_rubrics("m5", settings))
    payload = _payload_excerpt(traj, settings["judge_payload_chars"])
    user = (
        f"## TASK 上下文\n{_task_context(traj)}\n\n"
        f"## 事件资源包摘要（截断 {settings['judge_payload_chars']} 字符）\n{payload}\n\n"
        f"## 待评记录 body\n{traj.record_body}"
    )
    return system, user


def score(traj, config=None, judge=None):
    """Score."""
    settings = _settings(config)
    gold = traj.gold_fields
    gold_action = gold.get("record_action")

    if traj.record_text is None:
        if gold_action == "skip":
            return MetricResult(metric="m5", score=1.0, details={"correct_skip": True, "judge_status": "disabled"})
        if gold_action == "write":
            return MetricResult(
                metric="m5",
                score=0.0,
                details={"missing_record": True},
                reasons=["gold 要求写记录但未写"],
            )
        return MetricResult(
            metric="m5",
            score=None,
            details={"no_record": True, "no_gold": ["record_action"]},
            reasons=["无 gold 且未写记录，不可评"],
        )

    body = traj.record_body
    reasons, no_gold = [], []
    if gold_action == "skip":
        reasons.append("gold 要求 skip 但写了记录")

    links, resolved = _resolved_links(traj)
    resolution, broken = _link_resolution(traj, resolved)
    if broken:
        reasons.append(f"链接解析失败: {broken}")
    count_band = _count_band_score(len(links), settings["link_count_band"])
    if count_band < 1.0:
        reasons.append(f"链接数量 {len(links)} 不在带 {settings['link_count_band']}")
    expected_score, expected_checks = _expected_links_score(traj, gold, links, resolved)
    failed_checks = [name for name, ok in expected_checks.items() if not ok]
    if failed_checks:
        reasons.append(f"expected_links 未满足: {failed_checks}")
    if expected_score is None:
        no_gold.append("expected_links")
    link_subs = {"resolution": resolution, "count_band": count_band, "expected_links": expected_score}
    link_quality = weighted(link_subs, settings["link_weights"])

    must_mention = gold.get("must_mention")
    if must_mention:
        hits, total, missed = match_groups(body, must_mention)
        fact_coverage = hits / total
        if missed:
            reasons.append(f"关键事实未覆盖: {missed}")
    else:
        fact_coverage = None
        no_gold.append("must_mention")

    payload_chars = traj.event_payload_chars()
    compression, ratio = _compression_score(body, payload_chars, settings["compression_band"])
    if compression is not None and compression < 1.0:
        reasons.append(f"压缩比 {ratio:.3f} 超出压缩带 {settings['compression_band']}")

    history_bodies = [record.body for record in traj.history_records()]
    novelty, overlap = _novelty_score(body, history_bodies, settings["novelty_threshold"])
    if novelty < 1.0:
        reasons.append(f"与历史记录重复（相似度 {overlap:.2f}）")

    searchability, has_date, has_entity = _searchability_score(traj, body, gold)
    if searchability < 1.0:
        reasons.append("缺少日期或关键实体，可检索性不足")

    expected_language = gold.get("language")
    if expected_language:
        language = 1.0 if language_matches(body, expected_language) else 0.0
        if language < 1.0:
            reasons.append("语言与 gold 不一致")
    else:
        language = None
        no_gold.append("language")

    summary_subs = {
        "fact_coverage": fact_coverage,
        "compression": compression,
        "novelty": novelty,
        "searchability": searchability,
        "language": language,
    }
    summary_quality = weighted(summary_subs, settings["summary_weights"])

    sub_scores = {"link_quality": link_quality, "summary_quality": summary_quality}
    rule_score = weighted(sub_scores, settings["weights"])
    final_score = rule_score
    judge_status, judge_scores = "disabled", {}
    details = {
        "links": resolved,
        "broken_links": broken,
        "link_subs": link_subs,
        "summary_subs": summary_subs,
        "expected_links_checks": expected_checks,
        "compression_ratio": ratio,
        "payload_chars": payload_chars,
        "max_history_similarity": overlap,
        "has_date": has_date,
        "has_entity": has_entity,
        "rule_score": rule_score,
        "no_gold": no_gold,
    }

    if judge is not None and rule_score is not None:
        system, user = _judge_prompts(traj, settings)
        dimensions = rubrics.load_rubrics("m5", settings)
        try:
            verdict = judge.score_rubric(system, user, rubrics.dimension_names(dimensions))
            raw = verdict["scores"]
            judge_scores = {dim.name: clamp(float(raw.get(dim.name, 0.0)), 0.0, 5.0) for dim in dimensions}
            judge_mean = rubrics.judge_mean({name: value / 5.0 for name, value in judge_scores.items()}, dimensions)
            rule_weight, judge_weight = settings["rule_weight"], settings["judge_weight"]
            total_weight = rule_weight + judge_weight
            if total_weight > 0:
                final_score = (rule_weight * rule_score + judge_weight * judge_mean) / total_weight
            judge_status = "ok"
            details["judge_reasons"] = verdict.get("reasons", {})
        except Exception as exc:
            judge_status = "failed"
            details["judge_error"] = str(exc)

    details["judge_status"] = judge_status
    details["judge_scores"] = judge_scores
    return MetricResult(metric="m5", score=final_score, sub_scores=sub_scores, details=details, reasons=reasons)
