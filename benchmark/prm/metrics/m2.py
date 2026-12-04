"""M2 retrieval effectiveness: evidence recall, ranking, query quality, budget, recency."""

import math
import posixpath

from benchmark.prm.textutil import clamp, contains_term, match_groups, weighted
from benchmark.prm.metrics.base import MetricResult

DEFAULTS = {
    "weights": {"recall": 0.40, "ndcg": 0.20, "query_quality": 0.20, "budget": 0.10, "recency": 0.10},
    "local_search_min": 0,
    "local_search_max": 10,
    "recent_history_hours": 24,
}


def _settings(config):
    settings = {**DEFAULTS, **(config or {})}
    settings["weights"] = {**DEFAULTS["weights"], **(config or {}).get("weights", {})}
    return settings


def _all_groups_hit(text, groups):
    hits, total, _missed = match_groups(text, groups)
    return bool(total) and hits == total


def _evidence_label(evidence):
    return evidence.get("path") or f"keywords={evidence.get('keywords')!r}"


def _surfaced_rank(evidence, searches):
    """First search position (1-based) whose result surfaces this evidence, else None."""
    path = evidence.get("path")
    keywords = evidence.get("keywords") or []
    basename = posixpath.basename(str(path)) if path else None
    for rank, call in enumerate(searches, start=1):
        text = call.output_text or ""
        if path and (contains_term(text, path) or (basename and contains_term(text, basename))):
            return rank
        if keywords and _all_groups_hit(text, keywords):
            return rank
    return None


def _budget_score(count, low, high):
    if count < low:
        return clamp(1.0 - (low - count) / max(low, 1))
    if count > high:
        return clamp(1.0 - (count - high) / max(high, 1))
    return 1.0


def _recent_records(traj, hours):
    moment = traj.sim_time
    if moment is None:
        return []
    window = hours * 3600
    recent = []
    for record in traj.history_records():
        if record.timestamp is None:
            continue
        delta = (moment.replace(tzinfo=None) - record.timestamp.replace(tzinfo=None)).total_seconds()
        if 0 <= delta <= window:
            recent.append(record)
    return recent


def _recency_hit(record, searches):
    basename = posixpath.basename(record.path)
    return any(
        contains_term(call.query, record.path)
        or contains_term(call.query, basename)
        or contains_term(call.output_text, record.path)
        or contains_term(call.output_text, basename)
        for call in searches
    )


def score(traj, config=None, judge=None):
    """Score."""
    if not traj.messages and not traj.tool_calls:
        return MetricResult(
            metric="m2",
            score=None,
            details={"no_session": True},
            reasons=["无 session 轨迹，检索行为不可观测"],
        )
    settings = _settings(config)
    gold = traj.gold_fields
    searches = traj.search_calls
    reasons, no_gold = [], []

    evidence = [item for item in gold.get("history_evidence") or [] if isinstance(item, dict)]
    ranks = [_surfaced_rank(item, searches) for item in evidence]
    if evidence:
        surfaced = [rank for rank in ranks if rank is not None]
        recall = len(surfaced) / len(evidence)
        dcg = sum(1.0 / math.log2(rank + 1) for rank in surfaced)
        idcg = sum(1.0 / math.log2(position + 1) for position in range(1, len(evidence) + 1))
        ndcg = clamp(dcg / idcg) if idcg else None
        missed = [_evidence_label(item) for item, rank in zip(evidence, ranks) if rank is None]
        if missed:
            reasons.append(f"证据未被检索命中: {missed}")
    else:
        recall = ndcg = None
        no_gold.append("history_evidence")

    terms = gold.get("query_terms")
    if not terms:
        terms = [group for item in evidence for group in (item.get("keywords") or [])]
    if terms:
        good = sum(_all_groups_hit(call.query, terms) for call in searches)
        query_quality = good / len(searches) if searches else 0.0
        if query_quality < 1.0:
            reasons.append(f"检索词缺少关键实体（{good}/{len(searches)} 次合格）")
    else:
        query_quality = None
        no_gold.append("query_terms")

    expected = gold.get("expected_local_search") or {}
    low = expected.get("min", settings["local_search_min"])
    high = expected.get("max", settings["local_search_max"])
    count = len(searches)
    budget = _budget_score(count, low, high)
    if budget < 1.0:
        reasons.append(f"检索次数 {count} 超出预算 [{low}, {high}]")

    recent = _recent_records(traj, settings["recent_history_hours"])
    if recent:
        recent_hits = [record.path for record in recent if _recency_hit(record, searches)]
        recency = 1.0 if recent_hits else 0.0
        if not recent_hits:
            reasons.append("未检索近期历史记录")
    else:
        recent_hits = []
        recency = None

    sub_scores = {"recall": recall, "ndcg": ndcg, "query_quality": query_quality, "budget": budget, "recency": recency}
    details = {
        "search_count": count,
        "searches": [
            {"rank": rank, "tool": call.name, "query": (call.query or "")[:80]}
            for rank, call in enumerate(searches, start=1)
        ],
        "surfaced": [{"evidence": _evidence_label(item), "rank": rank} for item, rank in zip(evidence, ranks)],
        "budget_band": [low, high],
        "recent_history": [record.path for record in recent],
        "recent_history_hits": recent_hits,
        "no_gold": no_gold,
        "judge_status": "ignored" if judge is not None else "disabled",
    }
    return MetricResult(
        metric="m2",
        score=weighted(sub_scores, settings["weights"]),
        sub_scores=sub_scores,
        details=details,
        reasons=reasons,
    )
