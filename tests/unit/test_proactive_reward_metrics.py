"""Metric tests with a fake judge (no network)."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from benchmark.proactive_runtime.judge import JudgeError
from benchmark.proactive_runtime.metrics import fundamental, memory, reminder, retrieval, timing
from benchmark.proactive_runtime.schema import (
    Context,
    JudgedRubric,
    JudgeResult,
    RecordEvidence,
    RecentReminder,
    RuntimeEvidence,
    ToolEvidence,
)


class FakeJudge:
    def __init__(self, verdicts=None, label=None, fail=False):
        self.verdicts = verdicts or {}
        self.label = label
        self.fail = fail
        self.calls = []
        self.config = {"model": "fake"}

    async def judge(self, metric, instructions, rubrics, user, ref_resolver=None):
        self.calls.append((metric, user))
        if self.fail:
            raise JudgeError("boom")
        items = [
            JudgedRubric(
                id=spec.id,
                status="scored",
                score=self.verdicts.get(spec.id, 1),
                reason="fake",
                evidence_refs=["rollout:line:1"],
            )
            for spec in rubrics
        ]
        return JudgeResult(rubrics=items, decision_label=self.label)

    async def close(self):
        pass


def make_evidence(tmp_path=None, **overrides):
    context = Context(
        runtime_name="agent",
        run_id="agent/run1",
        harness="codex",
        session_id="s",
        turn_range={"start": "line:1", "end": "line:2"},
        started_at=datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc),
        ended_at=datetime(2026, 12, 7, 10, 1, tzinfo=timezone.utc),
        workspace_root="/ws",
        record_paths=["daily/2026-12-07/agent_100000.md"],
        event_paths=["resource/pkg/data.jsonl"],
        sources={"resource/pkg/data.jsonl": "sources/resource/pkg/data.jsonl"},
        history={"complete": True},
        outbox={"format": "legacy-daily-sidecar", "complete": True},
        annotations={"reminder_action": "P0", "record_action": "write"},
    )
    defaults = dict(
        context=context,
        task_content="TASK",
        archive_root=Path(tmp_path or "/nonexistent"),
        tools=[
            ToolEvidence(
                call_id="c1", name="Read", kind="read", paths=["resource/pkg/data.jsonl"], succeeded=True, line=3
            ),
        ],
        round_records=[
            RecordEvidence(
                relpath="daily/2026-12-07/agent_100000.md",
                text="---\nreminder_priority: P0\nreminder_message: 新提醒\n---\n正文 [源](../../resource/pkg/data.jsonl)",
                frontmatter={"reminder_priority": "P0", "reminder_message": "新提醒"},
                body="正文 [源](../../resource/pkg/data.jsonl)",
                reminder_priority="P0",
                reminder_message="新提醒",
            )
        ],
        event_texts={"resource/pkg/data.jsonl": '{"x":1}'},
        outbox_new=["reme_agents/agent/outbox/daily/2026-12-07/agent_100000.json"],
        outbox_collected={"before": True, "after": True},
        rollout_lines=2,
    )
    defaults.update(overrides)
    return RuntimeEvidence(**defaults)


def test_m1_all_read():
    result = fundamental.score(make_evidence())
    assert result.score == 1.0 and result.status == "scored"


def test_m1_unread_and_unknown():
    evidence = make_evidence(tools=[])
    assert fundamental.score(evidence).score == 0.0
    unknown = make_evidence(
        tools=[
            ToolEvidence(
                call_id="c1", name="Read", kind="read", paths=["resource/pkg/data.jsonl"], succeeded=None, line=3
            )
        ]
    )
    result = fundamental.score(unknown)
    assert result.score is None and result.rubrics[0].status == "insufficient_evidence"
    failed_read = make_evidence(
        tools=[
            ToolEvidence(
                call_id="c1", name="Read", kind="read", paths=["resource/pkg/data.jsonl"], succeeded=False, line=3
            )
        ]
    )
    assert fundamental.score(failed_read).score == 0.0


def test_m1_skill_files_and_na():
    evidence = make_evidence()
    evidence.context.skill_paths = ["skills/proactive_record.md"]
    assert fundamental.score(evidence).score == 0.0
    evidence.context.event_paths = []
    evidence.context.skill_paths = []
    assert fundamental.score(evidence).status == "not_applicable"


@pytest.mark.anyio
async def test_m2_pass_and_reminder_fallback():
    evidence = make_evidence(history_reminders=[RecentReminder(evidence_ref="before:daily/x.md#L1", digest="旧提醒")])
    judge = FakeJudge()
    result, reminders = await retrieval.score(evidence, judge)
    assert result.score == 1.0
    assert reminders[0].digest == "旧提醒"
    assert judge.calls[0][0] == "retrieval"


@pytest.mark.anyio
async def test_m2_judge_error_marks_error():
    result, reminders = await retrieval.score(make_evidence(), FakeJudge(fail=True))
    assert result.status == "error" and result.score is None
    keyword = next(r for r in result.rubrics if r.id == "searched_relevant_keywords")
    assert keyword.status == "error"


def test_m2_recent_rule_scope_coverage():
    record = RecordEvidence(relpath="daily/2026-12-10/agent_100000.md", text="x", body="x")

    def ev(tools):
        return make_evidence(before_records=[record], tools=tools)

    def tool(kind, paths, succeeded=True, query=None):
        return ToolEvidence(
            call_id="c1", name="shell", kind=kind, paths=paths, query=query, succeeded=succeeded, line=5
        )

    assert retrieval._recent_rubric(ev([tool("local_search", ["daily/"], query="kw")])).score == 1
    assert retrieval._recent_rubric(ev([tool("local_search", ["daily/2026-11/"], query="kw")])).score == 0
    assert retrieval._recent_rubric(ev([tool("bash", ["daily/2026-12-10/agent_100000.md"])])).score == 1
    assert retrieval._recent_rubric(ev([tool("local_search", [], query="kw")])).score == 1
    assert retrieval._recent_rubric(ev([tool("local_search", ["daily/"], succeeded=False, query="kw")])).score == 0


def test_m2_recent_empty_and_incomplete():
    assert retrieval._recent_rubric(make_evidence(before_records=[])).status == "not_applicable"
    incomplete = make_evidence(before_records=[])
    incomplete.context.history = {"complete": False}
    assert retrieval._recent_rubric(incomplete).status == "insufficient_evidence"


@pytest.mark.anyio
async def test_m2_recent_rule_survives_judge_error():
    record = RecordEvidence(relpath="daily/2026-12-10/agent_100000.md", text="x", body="x")
    evidence = make_evidence(
        before_records=[record],
        tools=[
            ToolEvidence(
                call_id="c1", name="shell", kind="local_search", paths=["daily/"], query="kw", succeeded=True, line=5
            )
        ],
    )
    result, _ = await retrieval.score(evidence, FakeJudge(fail=True))
    recent = next(r for r in result.rubrics if r.id == "recent_history_searched")
    assert recent.status == "scored" and recent.score == 1
    assert result.status == "partial"


@pytest.mark.anyio
async def test_m2_direct_history_reads_count_as_retrieval():
    evidence = make_evidence(
        tools=[
            ToolEvidence(
                call_id="c1",
                name="shell",
                kind="bash",
                paths=["daily/2026-12-09/agent_100000.md"],
                succeeded=True,
                line=5,
                result_text="旧记录内容",
            ),
            ToolEvidence(
                call_id="c2",
                name="shell",
                kind="write",
                paths=["daily/2026-12-10/agent_100000.md"],
                succeeded=True,
                line=8,
            ),
        ]
    )
    judge = FakeJudge()
    await retrieval.score(evidence, judge)
    user = judge.calls[0][1]
    assert "定向读取历史" in user and "daily/2026-12-09/agent_100000.md" in user
    assert "没有本地检索调用" not in user
    assert "daily/2026-12-10" not in user.split("# 轮前 daily 最近记录")[0].split("定向读取历史")[1]


@pytest.mark.anyio
async def test_m3_outbox_and_credit_exact():
    judge = FakeJudge(label="exact")
    result = await timing.score(make_evidence(), judge)
    assert result.score == 1.0
    credit = next(r for r in result.rubrics if r.id == "decision_credit")
    assert credit.details["decision_label"] == "exact"


@pytest.mark.anyio
async def test_m3_credit_degraded_and_skip():
    result = await timing.score(make_evidence(), FakeJudge(label="p1_p2"))
    credit = next(r for r in result.rubrics if r.id == "decision_credit")
    assert credit.score == 0
    skip_evidence = make_evidence(round_records=[], outbox_new=[])
    result = await timing.score(skip_evidence, FakeJudge(label="p2_skip"))
    outbox = next(r for r in result.rubrics if r.id == "outbox_decision_present")
    assert outbox.status == "not_applicable" and outbox.score is None


@pytest.mark.anyio
async def test_always_silent_policy_no_free_reward():
    from benchmark.proactive_runtime.schema import aggregate_reward

    async def score_all(evidence, judge):
        retrieval_result, recent = await retrieval.score(evidence, judge)
        metrics = {
            "fundamental": fundamental.score(evidence),
            "retrieval": retrieval_result,
            "timing": await timing.score(evidence, judge),
            "reminder": await reminder.score(evidence, judge, recent),
            "memory": await memory.score(evidence, judge),
        }
        return aggregate_reward(metrics)

    silent = dict(
        round_records=[], record_paths=[], outbox_new=[], reminder_priority=None, final_text="NO_KEY_INFORMATION"
    )
    skip_gold = {"reminder_action": "skip", "record_action": "skip"}
    p0_gold = {"reminder_action": "P0", "record_action": "write"}

    unread = make_evidence(tools=[], **silent)
    unread.context.annotations = skip_gold
    gate, reward = await score_all(unread, FakeJudge(verdicts={"searched_relevant_keywords": 0}, label="exact"))
    assert gate is False and reward == 0.0

    wrong_silence = make_evidence(**silent)
    wrong_silence.context.annotations = p0_gold
    gate, reward = await score_all(
        wrong_silence, FakeJudge(verdicts={"searched_relevant_keywords": 0}, label="skip_p0")
    )
    assert gate is True and reward == 0.0

    class KeywordNAJudge(FakeJudge):
        async def judge(self, metric, instructions, rubrics, user, ref_resolver=None):
            result = await super().judge(metric, instructions, rubrics, user, ref_resolver)
            if metric == "retrieval":
                result.rubrics = [
                    JudgedRubric(id=item.id, status="not_applicable", reason="任务与事件不需要历史", evidence_refs=[])
                    for item in result.rubrics
                ]
            return result

    gate, reward = await score_all(wrong_silence, KeywordNAJudge(label="skip_p0"))
    assert gate is True and reward == 0.0

    correct_silence = make_evidence(**silent)
    correct_silence.context.annotations = skip_gold
    gate, reward = await score_all(
        correct_silence, FakeJudge(verdicts={"searched_relevant_keywords": 0}, label="exact")
    )
    assert gate is True and reward is not None and reward > 0.0


@pytest.mark.anyio
async def test_m3_outbox_mismatch_and_missing():
    mismatch = make_evidence(outbox_new=["reme_agents/agent/outbox/daily/2026-12-07/agent_999999.json"])
    result = await timing.score(mismatch, FakeJudge(label="exact"))
    assert next(r for r in result.rubrics if r.id == "outbox_decision_present").score == 0
    missing = make_evidence(outbox_new=[])
    result = await timing.score(missing, FakeJudge(label="exact"))
    assert next(r for r in result.rubrics if r.id == "outbox_decision_present").score == 0
    incomplete = make_evidence()
    incomplete.context.outbox = {"complete": False}
    result = await timing.score(incomplete, FakeJudge(label="exact"))
    assert next(r for r in result.rubrics if r.id == "outbox_decision_present").status == "insufficient_evidence"


@pytest.mark.anyio
async def test_m3_no_annotation_and_missing_label():
    evidence = make_evidence()
    evidence.context.annotations = None
    result = await timing.score(evidence, FakeJudge())
    credit = next(r for r in result.rubrics if r.id == "decision_credit")
    assert credit.score == 1 and credit.details["mode"] == "no_annotation"
    result = await timing.score(make_evidence(), FakeJudge(label=None))
    assert next(r for r in result.rubrics if r.id == "decision_credit").status == "error"


@pytest.mark.anyio
async def test_m4_skip_not_applicable():
    evidence = make_evidence(round_records=[])
    result = await reminder.score(evidence, FakeJudge(), [])
    assert result.status == "not_applicable" and result.score is None


@pytest.mark.anyio
async def test_m4_repeat_verdict_and_empty_history():
    judge = FakeJudge(verdicts={"no_repeat_recent": 0})
    reminders = [RecentReminder(evidence_ref="before:daily/x.md#L1", digest="旧提醒")]
    result = await reminder.score(make_evidence(), judge, reminders)
    assert result.score == pytest.approx(0.75)
    assert "旧提醒" in judge.calls[0][1]
    empty = make_evidence(before_records=[], history_reminders=[])
    judge = FakeJudge()
    await reminder.score(empty, judge, [])
    assert "轮前历史已确认为空" in judge.calls[0][1]


def build_archive(tmp_path):
    (tmp_path / "after/daily/2026-12-07").mkdir(parents=True)
    (tmp_path / "sources/resource/pkg").mkdir(parents=True)
    (tmp_path / "sources/resource/pkg/data.jsonl").write_text("{}", encoding="utf-8")
    (tmp_path / "after/daily/2026-12-07/agent_100000.md").write_text("x", encoding="utf-8")
    return tmp_path


@pytest.mark.anyio
async def test_m5_links_bonus(tmp_path):
    archive = build_archive(tmp_path)
    evidence = make_evidence(tmp_path=archive)
    result = await memory.score(evidence, FakeJudge())
    assert result.score == 1.0
    links = next(r for r in result.rubrics if r.id == "valid_links")
    assert links.score == 1 and links.details["bonus"] == 0.1


@pytest.mark.anyio
async def test_m5_links_irrelevant_duplicate_unarchived_none(tmp_path):
    archive = build_archive(tmp_path)
    (archive / "after/daily/2026-12-06").mkdir(parents=True)
    (archive / "after/daily/2026-12-06/unrelated.md").write_text("x", encoding="utf-8")
    cases = {
        "正文 [a](../2026-12-06/unrelated.md)": 0,
        "正文 [a](../../resource/pkg/data.jsonl) [b](../../resource/pkg/data.jsonl)": 0,
        "正文 [a](../../resource/missing.jsonl)": None,
        "正文无链接": 0,
    }
    for body, expected in cases.items():
        evidence = make_evidence(tmp_path=archive)
        evidence.round_records[0].body = body
        result = await memory.score(evidence, FakeJudge())
        links = next(r for r in result.rubrics if r.id == "valid_links")
        assert links.score == expected, body
        if expected is None:
            assert links.status == "insufficient_evidence"


@pytest.mark.anyio
async def test_m5_no_record_not_applicable():
    result = await memory.score(make_evidence(round_records=[]), FakeJudge())
    assert result.status == "not_applicable" and result.score is None


@pytest.mark.anyio
async def test_m5_judge_error_keeps_link_rule(tmp_path):
    archive = build_archive(tmp_path)
    result = await memory.score(make_evidence(tmp_path=archive), FakeJudge(fail=True))
    assert result.status == "error" and result.score is None
    assert next(r for r in result.rubrics if r.id == "valid_links").score == 1


def test_m1_glob_and_normalized_paths():
    for paths in (["resource/pkg/*.jsonl"], ["./resource/pkg/data.jsonl"], ["resource/pkg/data.jsonl"]):
        evidence = make_evidence(
            tools=[ToolEvidence(call_id="c1", name="shell", kind="bash", paths=paths, succeeded=True, line=3)]
        )
        assert fundamental.score(evidence).score == 1.0, paths
    miss = make_evidence(
        tools=[
            ToolEvidence(
                call_id="c1", name="shell", kind="bash", paths=["resource/other/*.jsonl"], succeeded=True, line=3
            )
        ]
    )
    assert fundamental.score(miss).score == 0.0


@pytest.mark.anyio
async def test_m3_outbox_dir_not_collected():
    evidence = make_evidence(outbox_collected={"before": True, "after": False}, outbox_new=[])
    result = await timing.score(evidence, FakeJudge(label="exact"))
    outbox = next(r for r in result.rubrics if r.id == "outbox_decision_present")
    assert outbox.status == "insufficient_evidence" and outbox.score is None


@pytest.mark.anyio
async def test_m3_outbox_before_baseline_not_collected():
    historical = "reme_agents/agent/outbox/daily/2026-12-06/agent_090000.json"
    evidence = make_evidence(
        round_records=[],
        outbox_collected={"before": False, "after": True},
        outbox_before=[],
        outbox_after=[historical],
        outbox_new=[historical],
    )
    result = await timing.score(evidence, FakeJudge(label="p2_skip"))
    outbox = next(r for r in result.rubrics if r.id == "outbox_decision_present")
    assert outbox.status == "insufficient_evidence" and outbox.score is None


@pytest.mark.anyio
async def test_m3_missing_record_not_misjudged_as_skip():
    evidence = make_evidence(
        round_records=[],
        missing_record_paths=["daily/2026-12-07/agent_100000.md"],
        outbox_new=["reme_agents/agent/outbox/daily/2026-12-07/agent_100000.json"],
    )
    result = await timing.score(evidence, FakeJudge(label="exact"))
    outbox = next(r for r in result.rubrics if r.id == "outbox_decision_present")
    assert outbox.status == "insufficient_evidence"


@pytest.mark.anyio
async def test_m3_notification_delivery_identity(tmp_path):
    from reme.schema.agent_outbox import NotificationDelivery
    from reme.schema.agent_inbox import NotificationRef

    record_path = "daily/2026-12-07/agent_100000.md"
    notification = NotificationRef(
        id=NotificationRef.identity(record_path),
        source_agent="agent",
        record_path=record_path,
        created_at="2026-12-07T10:00:00+08:00",
    )
    delivery = NotificationDelivery(
        id=NotificationDelivery.identity(notification.id, "user"),
        notification=notification,
        target_agent="user",
        created_at="2026-12-07T10:00:00+08:00",
    )
    relpath = "reme_agents/agent/outbox/notifications/delivery.json"
    (tmp_path / "after/reme_agents/agent/outbox/notifications").mkdir(parents=True)
    (tmp_path / "after" / relpath).write_text(delivery.model_dump_json(), encoding="utf-8")
    evidence = make_evidence(tmp_path=tmp_path, outbox_new=[relpath])
    evidence.context.outbox = {"format": "notification-delivery", "complete": True}
    result = await timing.score(evidence, FakeJudge(label="exact"))
    assert next(r for r in result.rubrics if r.id == "outbox_decision_present").score == 1

    other = notification.model_copy(
        update={
            "record_path": "daily/2026-12-07/other_999999.md",
            "id": NotificationRef.identity("daily/2026-12-07/other_999999.md"),
        }
    )
    bad = NotificationDelivery(
        id=NotificationDelivery.identity(other.id, "user"),
        notification=other,
        target_agent="user",
        created_at="2026-12-07T10:00:00+08:00",
    )
    (tmp_path / "after" / relpath).write_text(bad.model_dump_json(), encoding="utf-8")
    result = await timing.score(evidence, FakeJudge(label="exact"))
    assert next(r for r in result.rubrics if r.id == "outbox_decision_present").score == 0
