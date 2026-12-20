"""Use the real plugin graph, file transactions and agent tools with synthetic data."""

from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import pytest
from finance_mcp.components.market import binance, commodities
from finance_mcp.components.news import cls, rolling
from finance_mcp.components.news.calendar import schedule
from finance_mcp.components.news.catalog import SOURCES
from finance_mcp.components.news.rss import article as rss_article

from reme import Application
from reme.components.connector import BaseConnector
from reme.config import resolve_app_config
from reme.core.job_scope import visible_jobs
from reme_finance_watch import agent, connector

pytestmark = pytest.mark.asyncio
START = datetime(2026, 6, 1, 12, 30, tzinfo=connector.SHANGHAI)
TARGET = "remefs://global/finance/OVERVIEW.md"


@pytest.fixture
def clock(monkeypatch, tmp_path):
    # Keep every provider behind a synthetic boundary, even in single-source tests.
    monkeypatch.delenv("FINANCE_METALS_ENABLED", raising=False)
    monkeypatch.delenv("GOLD_API_KEY", raising=False)
    monkeypatch.setattr(rolling, "request", AsyncMock(side_effect=AssertionError("Unexpected request")))
    monkeypatch.setattr(commodities, "request", AsyncMock(side_effect=AssertionError("Unexpected request")))
    monkeypatch.setattr(rolling, "download", AsyncMock(return_value=[]))
    monkeypatch.setattr(binance, "history", AsyncMock(side_effect=TimeoutError()))
    monkeypatch.setattr(commodities, "wti", AsyncMock(side_effect=TimeoutError()))
    clock = Mock(return_value=START)
    for module in [connector, agent]:
        monkeypatch.setattr(module, "now", clock)
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    return clock


def application(tmp_path, enabled=True, *, sqlite=False):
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
    if sqlite:
        config["components"]["storage"]["watch_db"] = {"backend": "sqlite"}
        config["components"]["file_system"]["default"]["storage"] = "watch_db"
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
    return dict(
        symbol="BTCUSDT", closed=False, open_time=day.replace(hour=0, minute=0), open=Decimal(100), close=Decimal(price)
    )


@pytest.fixture
def feeds(monkeypatch):
    news = AsyncMock(return_value=[])
    btc = AsyncMock(return_value=candle("101.2"))
    monkeypatch.setattr(cls, "download", news)
    monkeypatch.setattr(binance, "current_day", btc)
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
        assert "finance_sources" not in app.context.components["connector"]
    async with application(tmp_path) as app:
        assert isinstance(app.context.components["connector"]["finance_sources"], BaseConnector)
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


async def test_upgrade_retries_old_cls_page_before_resuming_cursor(tmp_path, clock, feeds):
    news, _ = feeds
    until = START - timedelta(hours=2)
    row = article(1, stamp=until - timedelta(minutes=1))
    async with application(tmp_path) as app:
        inbox = app.context.components["inbox"]["finance_watch"]
        await inbox.update(
            inbox.state_path,
            lambda state: state.update(
                cursors={"finance_cls": {"until": until.isoformat(), "seen": {"1": row["modified_at"]}}},
                pages={"finance_cls": [{"kind": "cls", **row}]},
                ready=[{"source": "finance_cls", "id": "pending"}],
            ),
        )
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        news.assert_not_awaited()
        event = batches[0][0]
        assert (event["kind"], event["source"], event["age_seconds"]) == ("news", "cls", 7260)
    async with application(tmp_path) as app:
        batches = reviewer(app)
        news.return_value = [row, article(2, stamp=until + timedelta(minutes=1))]
        await call(app, "run_finance_watch")
        news.assert_awaited_once_with(start=until - timedelta(minutes=2), end=until + timedelta(hours=1))
        assert [item["news_id"] for item in batches[0] if item["kind"] == "news"] == ["2"]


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
        assert [it["kind"] for it in batches[1]] == ["news"]
        assert news.call_args.kwargs["start"] <= START - timedelta(minutes=5)
        clock.return_value += timedelta(minutes=5)
        assert (await call(app, "run_finance_watch"))["status"] == "skipped"
        assert len(batches) == 2


async def test_task_controls_both_tools_and_retry_dedup(tmp_path, clock, feeds, monkeypatch):
    news, _ = feeds
    news.return_value = [article(1, title="BTC 上涨")]
    note = tmp_path / "global/finance/OVERVIEW.md"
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


async def test_provider_responses_reach_the_same_inbox(tmp_path, clock, monkeypatch):
    """Exercise both public feeds down to the HTTP boundary without running a server."""
    stamp = int(START.timestamp())
    midnight = START.replace(hour=0, minute=0)
    opened = int(midnight.timestamp()) * 1000
    rows = [
        {"id": 17, "ctime": stamp - 10, "content": "<b>快讯</b>"},
        {"id": 16, "ctime": stamp - 301, "content": "outside the initial window"},
    ]
    news = AsyncMock(return_value={"errno": 0, "data": {"roll_data": rows}})
    candle_row = [
        opened,
        "100",
        "106",
        "95",
        "105.1",
        "1",
        opened + 86_399_999,
        "105",
        2,
        "1",
        "105",
        "0",
    ]
    btc = AsyncMock(return_value=[candle_row])
    monkeypatch.setattr(cls, "request", news)
    monkeypatch.setattr(binance, "request", btc)
    monkeypatch.setattr(binance, "datetime", Mock(now=clock))
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        event, quote = batches[0]
        assert event["news_id"] == "17" and event["content"] == "快讯" and event["age_seconds"] == 10
        assert quote["change_pct"] == "5.1"
        assert btc.call_args.kwargs["params"] == {
            "symbol": "BTCUSDT",
            "interval": "1d",
            "timeZone": "8",
            "limit": 1,
        }
        clock.return_value += timedelta(minutes=5)
        await call(app, "run_finance_watch")
        assert [item["kind"] for item in batches[1]] == ["btc"]


def bulletin(source, i=1, stamp=START):
    if source.endswith("_calendar"):
        day = "2026-06-02" if source == "fomc_calendar" else "2026-06-01T12:40:00+08:00"
        return schedule(
            source, str(i), "release", datetime.fromisoformat(day) if "T" in day else datetime.fromisoformat(day).date()
        )
    return rss_article(
        str(i), "release", f"https://example.org/{source}/{i}", stamp.date() if source == "hkma" else stamp
    )


@pytest.mark.parametrize("sqlite", [False, True])
async def test_every_feed_uses_host_storage_and_resumes(tmp_path, clock, feeds, monkeypatch, sqlite):
    monkeypatch.chdir(tmp_path)
    alerts, btc = feeds
    alerts.return_value = [article(1)]
    polls = AsyncMock(side_effect=lambda source: [bulletin(source)])
    monkeypatch.setattr(rolling, "download", polls)
    minute_counts = []

    async def bars(symbol, start, end, *, daily):
        assert symbol == "BTCUSDT"
        if daily:
            assert end.hour == 0 and end - start == timedelta(days=2)
            return [candle(100, start), candle(105, start + timedelta(days=1))]
        count = (end - start) // timedelta(minutes=1)
        minute_counts.append(count)
        return [{"close": Decimal(100 if i == 0 else 102)} for i in range(count)]

    history = AsyncMock(side_effect=bars)
    oil = AsyncMock(return_value=[{"trade_date": START.date() - timedelta(days=3), "close": Decimal(61)}])
    monkeypatch.setattr(binance, "history", history)
    monkeypatch.setattr(commodities, "wti", oil)
    monkeypatch.setenv("FINANCE_METALS_ENABLED", "1")
    monkeypatch.setenv("GOLD_API_KEY", "test-history-token")

    async def gold(method, url, **options):
        if "/price/" in url:
            return {"symbol": url.split("/")[-1], "updatedAt": clock.return_value.isoformat(), "price": 241}
        await options["before_attempt"]()
        return {**options["params"], "open": 200, "low": 199, "high": 242, "close": 240}

    provider = AsyncMock(side_effect=gold)
    monkeypatch.setattr(commodities, "request", provider)
    async with application(tmp_path, sqlite=sqlite) as app:
        batch = reviewer(app, status="waiting")
        await call(app, "run_finance_watch")
        first = batch[0]
        events = [i for i in first if i["kind"] in ("news", "schedule")]
        assert {i["source"] for i in events} == set(SOURCES)
        assert len(events) == 9
        assert next(i for i in events if i["source"] == "hkma")["age_seconds"] is None
        assert all("age_seconds" not in item for item in events if item["kind"] == "schedule")
        quotes = {(i["dataset"], i["symbol"]): i for i in first if i["kind"] == "market"}
        assert len(quotes) == 7
        assert quotes["binance_1min", "BTCUSDT"]["change_24h_pct"] == "2"
        assert quotes["binance_daily", "BTCUSDT"]["change_pct"] == "5"
        assert quotes["wti_daily", "WTI"]["day"] == "2026-05-29"
        for symbol in ("XAU", "XAG"):
            assert quotes["metals_daily", symbol]["day"] == "2026-05-31"
            assert quotes["metals_spot", symbol]["price"] == "241"
        assert first[-1]["kind"] == "btc"
        inbox = app.context.components["inbox"]["finance_watch"]
        state = await inbox.state()
        assert len(state["gold_requests"]) == 2
        assert "test-history-token" not in str(state)
        assert len(state["market"]["minutes"]["closes"]) == 1441
    assert not (tmp_path / ".finance-mcp").exists()
    assert not (tmp_path / "resource/market").exists()
    assert (tmp_path / "agents/finance_watch/inbox.json").is_file() is not sqlite
    assert (tmp_path / "global/finance/OVERVIEW.md").is_file() is not sqlite
    clock.return_value += timedelta(minutes=5)
    btc.return_value = candle(107)
    async with application(tmp_path, sqlite=sqlite) as app:
        resumed = reviewer(app)
        await call(app, "run_finance_watch")
        assert [it["source"] for it in resumed[0] if "source" in it] == [it["source"] for it in events]
        assert resumed[0][-1]["change_pct"] == "7"
        assert polls.await_count == 8
        assert minute_counts == [1441, 10]
        assert history.await_count == 3
        assert oil.await_count == 1 and provider.await_count == 6
        clock.return_value += timedelta(minutes=5)
        await call(app, "run_finance_watch")
        assert all(it["kind"] in ("market", "btc") for it in resumed[1])
        assert [c.args[0] for c in polls.await_args_list[8:]] == ["nbs", "fed", "chinanews"]
        assert not await app.context.components["inbox"]["finance_watch"].has_pending()
        assert not await call(app, "manage_reminder", action="list")


async def test_news_overflow_age_revision_and_independent_errors(tmp_path, clock, feeds, monkeypatch):
    alerts, _ = feeds
    alerts.return_value = [article(i) for i in range(20)]
    old = bulletin("fed", 99, START - timedelta(days=2))
    latest = bulletin("fed", 21)
    fail = True

    async def download(source):
        if source == "fed":
            return [latest, old]
        if source == "ecb":
            if fail:
                raise TimeoutError
            return [bulletin("ecb", 22)]
        return []

    monkeypatch.setattr(rolling, "download", download)
    async with application(tmp_path, sqlite=True) as app:
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        assert len(batches[0]) == 21
    fail = False
    clock.return_value += timedelta(minutes=5)
    async with application(tmp_path, sqlite=True) as app:
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        assert [it["news_id"] for it in batches[0][:-1]] == ["21"]
        assert alerts.await_count == 1
        clock.return_value += timedelta(minutes=5)
        latest["content"] = "updated"
        await call(app, "run_finance_watch")
        assert [it["source"] for it in batches[1][:-1]] == ["fed", "ecb"]
        assert batches[1][0]["content"] == "updated"
        assert batches[1][0]["age_seconds"] == 600


async def test_no_false_24h_quote_and_history_quota_survives_restart(tmp_path, clock, feeds, monkeypatch):
    monkeypatch.setenv("FINANCE_METALS_ENABLED", "1")
    monkeypatch.setenv("GOLD_API_KEY", "fixture")
    monkeypatch.setattr(binance, "history", AsyncMock(return_value=[{"close": Decimal(1)}]))

    async def history(method, url, *, before_attempt=None, **options):
        if before_attempt:
            await before_attempt()
        raise TimeoutError

    monkeypatch.setattr(commodities, "request", history)
    for _ in range(2):
        async with application(tmp_path, sqlite=True) as app:
            batches = reviewer(app)
            for _ in range(3):
                await call(app, "run_finance_watch")
                clock.return_value += timedelta(minutes=5)
            assert all([it["kind"] for it in b] == ["btc"] for b in batches)
            state = await app.context.components["inbox"]["finance_watch"].state()
    assert len(state["gold_requests"]) == 10


async def test_schedule_times_and_rescheduled_events(tmp_path, clock, feeds, monkeypatch):
    meeting = bulletin("fomc_calendar")

    async def download(source):
        return [meeting] if source == "fomc_calendar" else []

    monkeypatch.setattr(rolling, "download", download)
    oil = AsyncMock(return_value=[{"trade_date": START.date(), "close": Decimal("60")}])
    monkeypatch.setattr(commodities, "wti", oil)
    async with application(tmp_path) as app:
        batches = reviewer(app)
        for hour, minute, expected in [(12, 30, 1), (20, 0, 1), (20, 5, 2)]:
            clock.return_value = START.replace(hour=hour, minute=minute)
            await call(app, "run_finance_watch")
            assert oil.await_count == expected
        meeting["scheduled_at"] = "2026-06-15"
        clock.return_value = START.replace(day=2, hour=6, minute=5)
        await call(app, "run_finance_watch")
        assert batches[-1][0]["scheduled_at"] == "2026-06-15"
