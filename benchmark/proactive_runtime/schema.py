"""Contract models and pure aggregation for the proactive runtime reward.

Rubric verdicts are binary (integer 0/1 or null); weights, normalization and the
total reward are computed here, never by the judge. See PLAN.md §3/§5.
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SCHEMA_VERSION = "runtime-reward-v1"
CONTEXT_SCHEMA_VERSION = "proactive-runtime-context-v1"
METRIC_NAMES = ("fundamental", "retrieval", "timing", "reminder", "memory")
DIMENSION_WEIGHTS = {"retrieval": 0.15, "timing": 0.20, "reminder": 0.35, "memory": 0.30}
LINK_BONUS = 0.1
RECENT_REMINDER_LIMIT = 5

DECISION_TABLE = {
    "exact": 1,
    "p0_p1": 1,
    "p2_skip": 1,
    "p1_p2": 0,
    "cross_two": 0,
    "skip_p1": 0,
    "skip_p0": 0,
}

RubricStatus = Literal["scored", "insufficient_evidence", "not_applicable", "error"]
MetricStatus = Literal["scored", "partial", "not_applicable", "insufficient_evidence", "error"]
DecisionLabel = Literal["exact", "p0_p1", "p2_skip", "p1_p2", "cross_two", "skip_p1", "skip_p0"]


def _binary_score(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError("rubric score must be integer 0 or 1 (bool/float/scale rejected)")
    return value


class RubricResult(BaseModel):
    """One atomic verdict; score is 0/1 only when status is scored."""

    id: str
    status: RubricStatus
    score: int | None = None
    weight: float = Field(default=1.0, gt=0)
    reason: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    details: dict = Field(default_factory=dict)

    _check_score = field_validator("score", mode="before")(_binary_score)

    @model_validator(mode="after")
    def consistent(self):
        if self.status == "scored" and self.score is None:
            raise ValueError("scored rubric requires an integer score")
        if self.status != "scored" and self.score is not None:
            raise ValueError("non-scored rubric must have null score")
        return self


class MetricResult(BaseModel):
    status: MetricStatus
    score: float | None = None
    applicable_count: int = 0
    scored_count: int = 0
    passed_count: int = 0
    coverage: float | None = None
    rubrics: list[RubricResult] = Field(default_factory=list)


class RuntimeReward(BaseModel):
    schema_version: Literal["runtime-reward-v1"] = SCHEMA_VERSION
    runtime_name: str
    run_id: str
    harness: Literal["codex", "claudecode"]
    gate_passed: bool | None = None
    reward: float | None = None
    metrics: dict[str, MetricResult]
    metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def fixed_metrics(self):
        if set(self.metrics) != set(METRIC_NAMES):
            raise ValueError(f"metrics must contain exactly {METRIC_NAMES}")
        return self


class Context(BaseModel):
    """Harbor archive identity and scope declaration (context.json v1)."""

    schema_version: Literal["proactive-runtime-context-v1"] = CONTEXT_SCHEMA_VERSION
    runtime_name: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    harness: Literal["codex", "claudecode"]
    session_id: str = Field(min_length=1)
    turn_range: dict
    started_at: datetime
    ended_at: datetime
    workspace_root: str = Field(min_length=1)
    record_paths: list[str] = Field(default_factory=list)
    event_paths: list[str] = Field(default_factory=list)
    skill_paths: list[str] = Field(default_factory=list)
    sources: dict[str, str] = Field(default_factory=dict)
    history: dict = Field(default_factory=dict)
    outbox: dict = Field(default_factory=dict)
    outcome: dict = Field(default_factory=dict)
    annotations: dict | None = None
    provenance: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def range_declared(self):
        if not isinstance(self.turn_range, dict) or "start" not in self.turn_range or "end" not in self.turn_range:
            raise ValueError("turn_range must declare start and end (line:N or turn id)")
        return self


class ToolEvidence(BaseModel):
    call_id: str
    name: str
    kind: Literal["read", "write", "local_search", "web", "bash", "other"]
    arguments_raw: str = ""
    arguments: dict | None = None
    paths: list[str] = Field(default_factory=list)
    query: str | None = None
    result_text: str | None = None
    succeeded: bool | None = None
    line: int
    turn_id: str | None = None
    agent: str = "main"


class MessageEvidence(BaseModel):
    role: str
    text: str
    line: int
    kind: str = "message"
    turn_id: str | None = None


class RecordEvidence(BaseModel):
    relpath: str
    text: str
    frontmatter: dict = Field(default_factory=dict)
    body: str = ""
    reminder_priority: str | None = None
    reminder_message: str | None = None
    timestamp: datetime | None = None


class RecentReminder(BaseModel):
    evidence_ref: str
    sent_at: str | None = None
    digest: str = ""


class RuntimeEvidence(BaseModel):
    """Unified evidence assembled from archive + rollout + TASK.md."""

    context: Context
    task_content: str
    archive_root: Path
    messages: list[MessageEvidence] = Field(default_factory=list)
    tools: list[ToolEvidence] = Field(default_factory=list)
    final_text: str | None = None
    before_records: list[RecordEvidence] = Field(default_factory=list)
    round_records: list[RecordEvidence] = Field(default_factory=list)
    history_reminders: list[RecentReminder] = Field(default_factory=list)
    event_texts: dict[str, str | None] = Field(default_factory=dict)
    outbox_before: list[str] = Field(default_factory=list)
    outbox_after: list[str] = Field(default_factory=list)
    outbox_new: list[str] = Field(default_factory=list)
    outbox_collected: dict[str, bool] = Field(default_factory=dict)
    missing_record_paths: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    input_hashes: dict[str, str] = Field(default_factory=dict)
    rollout_lines: int = 0

    @property
    def history_complete(self):
        return bool(self.context.history.get("complete"))

    @property
    def reminder_message(self):
        for record in self.round_records:
            if record.reminder_message:
                return record.reminder_message
        return None

    @property
    def reminder_priority(self):
        for record in self.round_records:
            if record.reminder_priority:
                return record.reminder_priority
        return None

    def resolve_ref(self, ref):
        """True when an evidence ref locates a real rollout line or archived file."""
        if not isinstance(ref, str):
            return False
        rollout_match = re.fullmatch(r"rollout:line:(\d+)", ref)
        if rollout_match:
            return 1 <= int(rollout_match.group(1)) <= self.rollout_lines
        archive_match = re.fullmatch(r"(before|after|sources):([^\s#]+)(?:#L(\d+))?", ref)
        if not archive_match:
            return False
        prefix, relpath, line = archive_match.groups()
        candidates = [self.archive_root / prefix / relpath]
        if prefix == "sources" and relpath in self.context.sources:
            candidates.append(self.archive_root / self.context.sources[relpath])
        root = self.archive_root.resolve()
        for candidate in candidates:
            path = candidate.resolve()
            if not path.is_relative_to(root) or not path.is_file():
                continue
            if line is None:
                return True
            with path.open(encoding="utf-8", errors="replace") as handle:
                count = sum(1 for _ in handle)
            return 1 <= int(line) <= count
        return False


class RubricSpec(BaseModel):
    """Data-only rubric definition owned by each metric module."""

    id: str
    check: str
    pass_when: str
    fail_when: str
    applicable_when: str = ""
    weight: float = Field(default=1.0, gt=0)


class JudgedRubric(BaseModel):
    id: str
    status: Literal["scored", "insufficient_evidence", "not_applicable"]
    score: int | None = None
    reason: str = Field(min_length=1)
    evidence_refs: list[str] = Field(default_factory=list)

    _check_score = field_validator("score", mode="before")(_binary_score)

    @model_validator(mode="after")
    def consistent(self):
        if (self.status == "scored") != (self.score is not None):
            raise ValueError("judge score/status disagree")
        return self


class JudgeResult(BaseModel):
    """Common structured-output schema; extensions are metric-specific."""

    rubrics: list[JudgedRubric]
    recent_reminders: list[RecentReminder] = Field(default_factory=list)
    decision_label: DecisionLabel | None = None


def _mean(items):
    total = sum(r.weight for r in items)
    return sum(r.weight * r.score for r in items) / total if total else None


def aggregate_metric(rubrics, *, gate=False, bonus_id=None, bonus_value=LINK_BONUS):
    """Weighted mean over scored rubrics; counts and coverage per PLAN §5.

    The bonus rubric stays in the counts for detail completeness but never
    affects status or coverage: link 0/null neither adds nor subtracts (§5.2).
    """
    applicable = [r for r in rubrics if r.status != "not_applicable"]
    scored = [r for r in applicable if r.status == "scored"]
    errors = [r for r in applicable if r.status == "error"]
    base_applicable = [r for r in applicable if r.id != bonus_id]
    base_scored = [r for r in scored if r.id != bonus_id]
    base_errors = [r for r in errors if r.id != bonus_id]

    if not base_applicable:
        status = "not_applicable"
    elif len(base_scored) == len(base_applicable):
        status = "scored"
    elif base_scored:
        status = "partial"
    elif base_errors:
        status = "error"
    else:
        status = "insufficient_evidence"

    coverage = None
    if base_applicable:
        coverage = sum(r.weight for r in base_scored) / sum(r.weight for r in base_applicable)

    if gate:
        if any(r.score == 0 for r in scored):
            score = 0.0
        elif applicable and len(scored) == len(applicable):
            score = 1.0
        else:
            score = None
    else:
        score = _mean(base_scored)
        if bonus_id and score is not None:
            bonus = next((r for r in rubrics if r.id == bonus_id), None)
            if bonus is not None and bonus.status == "scored" and bonus.score == 1:
                score = min(1.0, score + bonus_value)

    return MetricResult(
        status=status,
        score=score,
        applicable_count=len(applicable),
        scored_count=len(scored),
        passed_count=sum(1 for r in scored if r.score == 1),
        coverage=coverage,
        rubrics=list(rubrics),
    )


def aggregate_reward(metrics, weights=None):
    """M1 gate × renormalized M2–M5 weights; null semantics per PLAN §5.1."""
    weights = weights or DIMENSION_WEIGHTS
    gate_metric = metrics["fundamental"]
    gate_passed = None if gate_metric.score is None else bool(gate_metric.score)
    if gate_passed is False:
        return gate_passed, 0.0
    if gate_passed is None:
        return gate_passed, None
    dimensions = {
        name: metric
        for name, metric in metrics.items()
        if name != "fundamental" and metric.status != "not_applicable"
    }
    if not dimensions:
        return gate_passed, None
    if any(metric.status != "scored" or metric.score is None for metric in dimensions.values()):
        return gate_passed, None
    total = sum(weights[name] for name in dimensions)
    reward = sum(weights[name] * metric.score for name, metric in dimensions.items()) / total
    return gate_passed, reward
