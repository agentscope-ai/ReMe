"""M3 Disturb/timing: reminder priority and record action vs gold (rule-based)."""

from benchmark.prm.trajectory import PRIORITIES
from benchmark.prm.textutil import weighted
from benchmark.prm.metrics.base import MetricResult

DEFAULTS = {
    "weights": {"reminder_match": 0.8, "record_match": 0.2},
    "credit_matrix": {
        "P0->P1": 0.5,
        "P1->P0": 0.5,
        "P1->P2": 0.5,
        "P2->P1": 0.5,
        "P0->P2": 0.1,
        "P2->P0": 0.1,
        "skip->P2": 0.25,
        "P2->skip": 0.25,
        "skip->P1": 0.1,
        "P1->skip": 0.1,
        "skip->P0": 0.0,
        "P0->skip": 0.0,
    },
}


def _settings(config):
    config = config or {}
    return {
        "weights": {**DEFAULTS["weights"], **(config.get("weights") or {})},
        "credit_matrix": {**DEFAULTS["credit_matrix"], **(config.get("credit_matrix") or {})},
    }


def _reminder_credit(gold_action, pred_action, matrix):
    if gold_action == pred_action:
        return 1.0
    return float(matrix.get(f"{gold_action}->{pred_action}", 0.0))


def score(traj, config=None, judge=None):  # pylint: disable=unused-argument
    """Score."""
    settings = _settings(config)
    gold = traj.gold_fields
    gold_reminder = gold.get("reminder_action")
    pred_reminder = traj.reminder_action
    gold_record = gold.get("record_action")
    pred_record = traj.record_action
    sub_scores = {"reminder_match": None, "record_match": None}
    reasons = []

    if gold_reminder in PRIORITIES and pred_reminder is not None:
        credit = _reminder_credit(gold_reminder, pred_reminder, settings["credit_matrix"])
        sub_scores["reminder_match"] = credit
        if credit < 1.0:
            reasons.append(f"提醒等级偏差：gold={gold_reminder} pred={pred_reminder}（credit={credit}）")

    if gold_record in ("write", "skip"):
        matched = 1.0 if gold_record == pred_record else 0.0
        sub_scores["record_match"] = matched
        if matched < 1.0:
            reasons.append(f"记录动作与 gold 不一致：gold={gold_record} pred={pred_record}")

    total = weighted(sub_scores, settings["weights"])
    details = {
        "gold_reminder_action": gold_reminder,
        "pred_reminder_action": pred_reminder,
        "gold_record_action": gold_record,
        "pred_record_action": pred_record,
        "no_gold_reminder": gold_reminder not in PRIORITIES,
        "no_gold_record": gold_record not in ("write", "skip"),
        "pred_reminder_undecidable": pred_reminder is None,
    }
    return MetricResult(metric="m3", score=total, sub_scores=sub_scores, details=details, reasons=reasons)
