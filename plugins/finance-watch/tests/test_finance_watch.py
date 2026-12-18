"""Use the real plugin graph, file transactions and agent tools with synthetic data."""

from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import pytest
from finance_mcp.steps import BinanceKlinesDownloadStep, ClsNewsDownloadStep

from reme import Application
from reme.components.connector import BaseConnector
from reme.config import resolve_app_config
from reme.core.job_scope import visible_jobs
from reme_finance_watch import agent, connector

pytestmark = pytest.mark.asyncio
START = datetime(2026, 6, 1, 12, 30, tzinfo=connector.SHANGHAI)
TARGET = "remefs://dream_global/finance/OVERVIEW.md"


@pytest.fixture
def clock(monkeypatch, tmp_path):
    clock = Mock(return_value=START)
    for module in [connector, agent]:
        monkeypatch.setattr(module, "now", clock)
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    return clock


def application(tmp_path, enabled=True):
    config = resolve_app_config(
        plugins=["finance-watch"] if enabled else [],
        workspace_dir=str(tmp_path),
        language="zh",
        log_config=False,
        log_to_file=False,
        log_to_console=False,
    )
    if enabled:
        config["jobs"]["manage_agent"]["steps"][0]["agent_names"] = ["finance_watch"]
    app = Application(**config)
    app.context.schedule_cron = False
    return app


async def call(app, job, **kwargs):
    response = await app.run_job(job, **kwargs)
    assert response.success, response.answer
    return response.answer


def article(i, *, title="央行公布利率决议", stamp=START - timedelta(minutes=1)):
    return dict(
        news_id=str(i),
        title=title,
        content=title,
        url=f"https://www.cls.cn/detail/{i}",
        published_at=stamp.isoformat(),
        modified_at=stamp.isoformat(),
    )


def candle(price, day=START):
    return dict(open_time=day.replace(hour=0, minute=0), open=Decimal(100), close=Decimal(price))


@pytest.fixture
def feeds(monkeypatch):
    news = AsyncMock(return_value=[])
    btc = AsyncMock(return_value=candle("101.2"))
    monkeypatch.setattr(ClsNewsDownloadStep, "download", news)
    monkeypatch.setattr(BinanceKlinesDownloadStep, "download_daily", btc)
    return news, btc


def reviewer(app, *, review=None, status="completed"):
    wrapper = app.context.components["agent_wrapper"]["default"]
    batches = []

    async def reply(query, **kwargs):
        opts = await wrapper._session_options(kwargs)
        assert set(opts["job_tools"]) == {"read_inbox", "shell", "apply_patch", "update_frontmatter", "manage_reminder"}
        assert "output_schema" not in kwargs and "reme_shell.cmd" not in query
        for skill in ["record-skill", "reminder_skill"]:
            assert wrapper.prompt.load_skill(skill) in query
        args = opts["injected_job_kwargs"]
        items = (await call(app, "read_inbox", **args))["items"]
        assert items == (await call(app, "read_inbox", **args))["items"]
        batches.append(items)
        if review:
            await review(query, args)
        return {"status": status}

    wrapper.reply = reply
    return batches


async def test_single_private_job_and_disabled_stops_polling(tmp_path, clock, feeds):
    news, btc = feeds
    async with application(tmp_path, enabled=False) as app:
        assert "finance_cls" not in app.context.components["connector"]
    async with application(tmp_path) as app:
        assert isinstance(app.context.components["connector"]["finance_cls"], BaseConnector)
        assert not any("finance" in name for name in visible_jobs(app.context))
        assert {n for n in app.context.jobs if "finance" in n} == {"run_finance_watch"}
        job = app.context.jobs["run_finance_watch"]
        assert job.cron_expr == "*/5 * * * *" and job.wake_on is None
        batches = reviewer(app)
        await call(app, "manage_agent", action="disable", agent_name="finance_watch")
        await call(app, "run_finance_watch")
        news.assert_not_awaited()
        btc.assert_not_awaited()
        await call(app, "manage_agent", action="enable", agent_name="finance_watch")
        assert (await call(app, "run_finance_watch"))["status"] == "completed"
        news.assert_awaited_once_with(start=START - timedelta(minutes=5), end=START)
        btc.assert_awaited_once_with("BTCUSDT")
        assert len(batches) == 1 and batches[0][0]["change_pct"] == "1.2"


async def test_all_quotes_and_news_reach_agent_without_automatic_alerts(tmp_path, clock, feeds):
    news, btc = feeds
    news.return_value = [article(1, title="央行降息，BTC 上涨"), article(2, title="普通快讯")]
    btc.side_effect = [candle(p) for p in ["105", "95", "105.001", "94", "100", "100"]]
    async with application(tmp_path) as app:
        batches = reviewer(app)
        for expected in ["5", "-5", "5.001", "-6", "0", "0"]:
            await call(app, "run_finance_watch")
            quotes = [item for item in batches[-1] if item["kind"] == "btc"]
            assert len(quotes) == 1 and Decimal(quotes[0]["change_pct"]) == Decimal(expected)
            assert quotes[0]["sampled_at"] == clock.return_value.isoformat()
            assert quotes[0]["day"] == "2026-06-01" and quotes[0]["symbol"] == "BTCUSDT"
            news.return_value = []
            clock.return_value += timedelta(minutes=5)
        assert [r["news_id"] for r in batches[0][:-1]] == ["1", "2"]
        assert all(len(b) == 1 for b in batches[1:])
        assert btc.await_count == len(batches) == 6
        assert not await call(app, "manage_reminder", action="list")


async def test_backlog_same_second_retries_fresh_quote_and_restart(tmp_path, clock, feeds):
    news, btc = feeds
    rows = [article(i) for i in range(22)]
    news.return_value = rows
    async with application(tmp_path) as app:
        first = reviewer(app, status="waiting")
        assert (await call(app, "run_finance_watch"))["status"] == "waiting"
        assert len(first[0]) == 21
        assert await app.context.components["inbox"]["finance_watch"].has_pending()
    clock.return_value += timedelta(days=1)
    btc.return_value = candle("94", day=clock.return_value)
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        assert news.await_count == 1
        assert [r["news_id"] for r in batches[0][:-1]] == [r["news_id"] for r in first[0][:-1]]
        assert first[0][0]["age_seconds"] == 60 and batches[0][0]["age_seconds"] == 86460
        assert batches[0][-1]["change_pct"] == "-6" and batches[0][-1]["day"] == "2026-06-02"
        clock.return_value += timedelta(minutes=5)
        await call(app, "run_finance_watch")
        assert news.call_args.kwargs["start"] <= START - timedelta(minutes=1)
        assert list(map(len, batches)) == [21, 3]
        assert [row["news_id"] for batch in batches for row in batch[:-1]] == list(map(str, range(22)))
        assert not await app.context.components["inbox"]["finance_watch"].has_pending()


async def test_one_failed_feed_does_not_block_the_other(tmp_path, clock, feeds):
    news, btc = feeds
    news.side_effect = [OSError("unavailable"), [article(1)], []]
    btc.side_effect = [candle("100"), TimeoutError(), candle("102", START - timedelta(days=1))]
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        assert [it["kind"] for it in batches[0]] == ["btc"]
        clock.return_value += timedelta(minutes=5)
        await call(app, "run_finance_watch")
        assert [it["kind"] for it in batches[1]] == ["cls"]
        assert news.call_args.kwargs["start"] <= START - timedelta(minutes=5)
        clock.return_value += timedelta(minutes=5)
        assert (await call(app, "run_finance_watch"))["status"] == "skipped"
        assert len(batches) == 2


async def test_task_controls_both_tools_and_retry_dedup(tmp_path, clock, feeds, monkeypatch):
    news, _ = feeds
    news.return_value = [article(1, title="BTC 上涨")]
    note = tmp_path / "dream_global/finance/OVERVIEW.md"
    note.parent.mkdir(parents=True)
    note.write_text("---\ntopic_name: finance\ndescription: 观察\n---\n旧报价\n用户备注\n")
    task = tmp_path / "agents/finance_watch/TASK.md"
    seen = []

    async def review(query, args):
        assert query.endswith(task.read_text().strip())
        seen.append(await call(app, "manage_reminder", action="list", **args))
        if not seen[-1]:
            relative = TARGET.removeprefix("remefs://")
            patch = f"*** Begin Patch\n*** Update File: {relative}\n@@\n-旧报价\n+最新决议\n*** End Patch"
            await call(app, "apply_patch", patch=patch, **args)
            await call(app, "update_frontmatter", path=TARGET, key="description", value="金融观察", **args)
        await call(
            app,
            "manage_reminder",
            action="add",
            dedup_key="demo",
            message={"priority": "P1", "title": "自定义观察", "content": "达到任务要求的 1%"},
            **args,
        )

    async with application(tmp_path) as app:
        default = await call(app, "manage_agent", action="get_task", agent_name="finance_watch")
        assert "金融和 AI 观察" in default["task"] and not task.exists()
        await call(app, "manage_agent", action="update_task", agent_name="finance_watch", task="涨幅超过 1% 时提醒我。")
        reviewer(app, review=review)
        inbox = app.context.components["inbox"]["finance_watch"]
        monkeypatch.setattr(inbox, "ack", AsyncMock(side_effect=OSError("interrupted")))
        assert not (await app.run_job("run_finance_watch")).success
        assert await inbox.has_pending()
        assert "最新决议\n用户备注" in note.read_text() and "金融观察" in note.read_text()
        assert not seen[0]
    async with application(tmp_path) as app:
        assert task.read_text() == "涨幅超过 1% 时提醒我。"
        await call(
            app,
            "manage_agent",
            action="update_task",
            agent_name="finance_watch",
            task="重试同一次自定义观察，保留原键。",
        )
        reviewer(app, review=review)
        await call(app, "run_finance_watch")
        notices = await call(app, "manage_reminder", action="list")
        assert len(notices) == 1 and notices == seen[1]
        assert notices[0]["source"] == "finance_watch"
        assert await call(app, "manage_agent", action="reset_task", agent_name="finance_watch") == default
        assert not task.exists()
        assert not await app.context.components["inbox"]["finance_watch"].has_pending()


async def test_unread_batch_is_not_acknowledged(tmp_path, clock, feeds):
    news, _ = feeds
    news.return_value = [article(1)]
    async with application(tmp_path) as app:
        app.context.components["agent_wrapper"]["default"].reply = AsyncMock(return_value={"status": "completed"})
        assert not (await app.run_job("run_finance_watch")).success
        assert await app.context.components["inbox"]["finance_watch"].has_pending()
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        assert batches[0][0]["news_id"] == "1"


async def test_same_source_revision_is_new_but_same_version_is_consumed_once(tmp_path, clock, feeds):
    news, _ = feeds
    row = article(1)
    news.return_value = [row]
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        clock.return_value += timedelta(minutes=5)
        news.return_value = [
            row,
            article(2, title="另一条改标题的快讯", stamp=clock.return_value - timedelta(minutes=1)),
        ]
        await call(app, "run_finance_watch")
        clock.return_value += timedelta(minutes=5)
        news.return_value = [
            news.return_value[1] | {"modified_at": clock.return_value.isoformat(), "content": "更正公告"}
        ]
        await call(app, "run_finance_watch")
        assert [[item["news_id"] for item in b[:-1]] for b in batches] == [["1"], ["2"], ["2"]]
        assert batches[-1][0]["content"] == "更正公告"


async def test_late_page_does_not_reopen_consumed_history(tmp_path, clock, feeds):
    news, _ = feeds
    rows = [article(0, stamp=START - timedelta(minutes=3))]

    async def download(*, start, end):
        return [row for row in rows if start <= datetime.fromisoformat(row["published_at"]) < end]

    news.side_effect = download
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        # More than a page arrives late, inside the two-minute overlap.
        rows.extend(article(i) for i in range(1, 22))
        for _ in range(2):
            clock.return_value += timedelta(minutes=5)
            await call(app, "run_finance_watch")
        assert [r["news_id"] for batch in batches for r in batch[:-1]] == list(map(str, range(22)))
