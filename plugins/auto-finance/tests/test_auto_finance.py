"""Use the real plugin graph, file transactions and agent tools with synthetic data."""

from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import pytest
from reme_auto_finance.components import agent, connector
from reme_auto_finance.sources import cls, prices, rolling
from reme_auto_finance.sources.time import SHANGHAI

from reme import ReMe
from reme.app.core import Caller
from reme.plugins.context.components.inbox.batch import encoded_items
from reme.plugins.context_agent.components.codex_app_server.tool_config import (
    bind_dynamic_tools,
)
from reme.plugins.context_agent.runtime.tools import invoke_tool

pytestmark = pytest.mark.asyncio
START = datetime(2026, 6, 1, 12, 30, tzinfo=SHANGHAI)
TARGET = "remefs://plugin/auto-finance/SUMMARY.md"


@pytest.fixture(autouse=True)
def clock(monkeypatch, tmp_path):
    monkeypatch.delenv("FINANCE_METALS_ENABLED", raising=False)
    monkeypatch.delenv("GOLD_API_KEY", raising=False)
    clock = Mock(return_value=START)
    for module in [connector, agent]:
        monkeypatch.setattr(module, "now", clock)
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    return clock


def application(tmp_path, enabled=True, *, sqlite=False, combined=False):
    plugins = ["auto-memory", "auto-dream", "auto-project"] if combined or not enabled else []
    if enabled:
        plugins.append("auto-finance")
    components = {"storage": {"file-system.local": {"backend": "sqlite"}}} if sqlite else {}
    return ReMe(workspace={"root": str(tmp_path)}, plugins=plugins, language="zh", components=components)


async def invoke(app, name, **kwargs):
    job = app.job_manager.jobs[name]
    injected = {key: kwargs.pop(key) for key in list(kwargs) if key.startswith("_")}
    if injected:
        return await invoke_tool(job, kwargs, injected, {name})
    return await app.call(name, **kwargs)


async def call(app, job, **kwargs):
    response = await invoke(app, job, **kwargs)
    assert response.success, response.metadata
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
    monkeypatch.setattr(rolling, "download", AsyncMock(return_value=[]))
    monkeypatch.setattr(prices, "history", AsyncMock(side_effect=TimeoutError()))
    monkeypatch.setattr(prices, "wti", AsyncMock(side_effect=TimeoutError()))
    monkeypatch.setattr(cls, "download", news)
    monkeypatch.setattr(prices, "current_day", btc)
    return news, btc


def reviewer(app, *, review=None, status="completed"):
    wrapper = app.graph.items["agent_wrapper", "default"]
    batches = []

    async def reply(query, **kwargs):
        opts = wrapper._session_options(kwargs)
        args = opts["injected_job_kwargs"]
        items = (await call(app, "read_inbox", **args))["items"]
        batches.append(items)
        if review:
            await review(query, opts)
        return {"status": status}

    wrapper.reply = reply
    return batches


async def test_finance_tools_match_the_message_batch(tmp_path, feeds):
    async with application(tmp_path, combined=True) as app:
        wrapper = await app.component("agent_wrapper")
        memory = await app.component("context_agent", "auto_memory")

        async def review(query, options):
            args = options["injected_job_kwargs"]
            assert (await call(app, "read_inbox", **args))["items"] == batches[-1]
            assert set(options["job_tools"]) == {*memory.job_tools, "reminder_outbox"}
            assert wrapper.system_prompt.startswith(memory.system_prompt + "\n\n")
            record = "remefs://skills/builtin/reme-record/SKILL.md"
            assert record in wrapper.system_prompt and record not in query
            assert "remefs://skills/builtin/reme-fs-mcp/SKILL.md" in wrapper.system_prompt
            assert "SUMMARY.md" in await call(app, "shell", cmd=f"cat {record}", **args)
            assert TARGET.rsplit("/", 1)[0] in query and "`read_inbox`" not in query
            declarations, targets = bind_dynamic_tools(wrapper._bound_tools(options), args)
            tools = {tool["name"]: tool for tool in declarations}
            assert tools.keys() == targets.keys()
            assert "age_seconds" in tools["reme_read_inbox"]["description"]
            assert all("remefs://plugin/auto-finance" not in tool["description"] for tool in tools.values())
            actions = tools["reme_reminder_outbox"]["inputSchema"]["properties"]["action"]["enum"]
            assert actions == ["list", "add", "cancel"]
            assert not (await invoke(app, "shell", cmd=f"echo bad > {TARGET}", **args)).success
            outside = "*** Begin Patch\n*** Add File: remefs://global/other.md\n+bad\n*** End Patch"
            assert not (await invoke(app, "apply_patch", patch=outside, **args)).success

        batches = reviewer(app, review=review)
        assert (await call(app, "run_auto_finance"))["status"] == "completed"


async def test_plugin_agents_follow_the_application(tmp_path):
    builtins = {"auto_memory", "auto-dream", "auto-project"}
    async with application(tmp_path, combined=True) as app:
        agents = await call(app, "manage_agent", action="list")
        assert {row["agent_name"] for row in agents} == builtins | {"auto-finance"}
        inbox = await app.component("inbox", "auto-finance")
        assert str(inbox.root) == "remefs://agents/plugin/auto-finance"
        assert not (tmp_path / "agents/auto-finance").exists()
        for name in ("local_codex", "local_claude"):
            connector = await app.component("connector", name)
            assert {inbox.name for inbox in connector.recipients} == builtins

    async with application(tmp_path, enabled=False) as app:
        assert "finance_sources" not in app.component_names("connector")
        agents = await call(app, "manage_agent", action="list")
        assert {row["agent_name"] for row in agents} == builtins
        assert not (await invoke(app, "manage_agent", action="get_task", agent_name="auto-finance")).success


async def test_single_private_job_and_disabled_stops_polling(tmp_path, feeds, monkeypatch):
    monkeypatch.setitem(rolling.SOURCES, "extra", ("https://example.org", 1))
    news, btc = feeds
    async with application(tmp_path) as app:
        assert app.config.plugins == ["file-system", "context", "context-agent", "auto-finance"]
        assert set(app.component_names("connector")) == {"finance_sources"}
        agents = await call(app, "manage_agent", action="list")
        assert [row["agent_name"] for row in agents] == ["auto-finance"]
        jobs = set(app.job_manager.jobs)
        assert {"shell", "read_inbox", "reminder_outbox"} <= jobs
        assert "manage_project" not in jobs
        assert {name for name in jobs if "finance" in name} == {"run_auto_finance"}
        assert not any(name.startswith(("watch_", "capture_")) for name in jobs)
        assert {name for name in jobs if name.startswith("run_auto_")} == {"run_auto_finance"}
        assert not any("finance" in name for name in app.job_manager.public(Caller(protocol="http")))
        schedule = app.config.schedules["record"]
        assert schedule.cron == "*/5 * * * *" and schedule.wake_on is None
        batches = reviewer(app)
        disabled = await call(app, "manage_agent", action="disable", agent_name="auto-finance")
        assert not disabled["enabled"]
        assert await call(app, "manage_agent", action="list", agent_name="auto-finance") == [disabled]
        await call(app, "run_auto_finance")
        rolling.download.assert_not_awaited()
        news.assert_not_awaited()
        btc.assert_not_awaited()
        await call(app, "manage_agent", action="enable", agent_name="auto-finance")
        assert (await call(app, "run_auto_finance"))["status"] == "completed"
        news.assert_awaited_once_with(start=START - timedelta(minutes=5), end=START)
        btc.assert_awaited_once_with()
        polled = {call.args[0] for call in rolling.download.await_args_list}
        assert polled == set((await app.component("connector", "finance_sources")).feeds) - {"cls"}
        assert "extra" not in polled
        assert not await (await app.component("inbox", "auto-finance")).has_pending()
        assert len(batches) == 1 and batches[0][0]["change_pct"] == "1.2"


async def test_all_quotes_and_news_reach_agent_without_automatic_alerts(tmp_path, clock, feeds):
    news, btc = feeds
    news.return_value = [article(1, title="央行降息，BTC 上涨"), article(2, title="普通快讯")]
    observations = [("105.001", "5.001"), ("94", "-6"), ("100", "0"), ("100", "0")]
    async with application(tmp_path) as app:
        batches = reviewer(app)
        for price, expected in observations:
            btc.return_value = candle(price)
            await call(app, "run_auto_finance")
            quote = batches[-1][-1]
            assert quote["kind"] == "btc" and quote["change_pct"] == expected
            assert quote["sampled_at"] == clock.return_value.isoformat()
            assert quote["day"] == "2026-06-01" and quote["symbol"] == "BTCUSDT"
            news.return_value = []
            clock.return_value += timedelta(minutes=5)
        assert [r["news_id"] for r in batches[0][:-1]] == ["1", "2"]
        assert all(len(b) == 1 for b in batches[1:])
        assert btc.await_count == len(batches) == len(observations)
        assert not await call(app, "reminder_inbox", action="list")


async def test_news_does_not_split_the_market_snapshot(tmp_path, feeds, monkeypatch):
    news, _ = feeds
    news.return_value = [article(1), article(2)]
    quotes = [
        {"kind": "market", "symbol": "BTCUSDT", "dataset": "binance_1min"},
        {"kind": "market", "symbol": "BTCUSDT", "dataset": "binance_daily"},
        {"kind": "market", "symbol": "WTI", "dataset": "wti_daily"},
        {"kind": "btc", "symbol": "BTCUSDT", "dataset": "binance_daily"},
    ]
    sample = AsyncMock(return_value=quotes)
    monkeypatch.setattr(agent.MarketSampler, "sample", sample)
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_auto_finance")
        messages, market = batches
        assert [row["news_id"] for row in messages] == ["1", "2"]
        assert market == quotes
        sample.assert_awaited_once_with(pending=True)
        inbox = await app.component("inbox", "auto-finance")
        assert not await inbox.has_pending()

        # Individually valid quotes must stay readable even when one symbol spans several batches.
        news.return_value = []
        inbox.batch_max_bytes = max(len(encoded_items([quote])) for quote in quotes)
        batches.clear()
        await call(app, "run_auto_finance")
        assert len(batches) == len(quotes)
        assert all([quote] in batches for quote in quotes)

        batches.clear()
        sample.return_value = []
        assert (await call(app, "run_auto_finance"))["status"] == "skipped"
        assert not batches


async def test_backlog_same_second_retries_fresh_quote_and_restart(tmp_path, clock, feeds):
    news, btc = feeds
    rows = [article(i) for i in range(22)]
    news.return_value = rows
    async with application(tmp_path) as app:
        first = reviewer(app, status="waiting")
        assert (await call(app, "run_auto_finance"))["status"] == "waiting"
        assert len(first[0]) == 5
        assert await (await app.component("inbox", "auto-finance")).has_pending()
    clock.return_value += timedelta(days=1)
    btc.return_value = candle("94", day=clock.return_value)
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_auto_finance")
        assert news.await_count == 2
        assert [r["news_id"] for r in batches[0]] == [r["news_id"] for r in first[0]]
        assert first[0][0]["age_seconds"] == 60 and batches[0][0]["age_seconds"] == 86460
        assert list(map(len, batches)) == [5, 5, 5, 5, 3]
        latest = batches[-1][-1]
        assert latest["change_pct"] == "-6" and latest["day"] == "2026-06-02"
        assert news.call_args.kwargs["start"] <= START - timedelta(minutes=1)
        assert [row["news_id"] for batch in batches for row in batch if row["kind"] == "news"] == list(
            map(str, range(22))
        )
        assert btc.await_count == 2
        assert not await (await app.component("inbox", "auto-finance")).has_pending()


async def test_one_failed_feed_does_not_block_the_other(tmp_path, clock, feeds):
    news, btc = feeds
    news.side_effect = [OSError("unavailable"), [article(1)], []]
    btc.side_effect = [candle("100"), TimeoutError(), candle("102", START - timedelta(days=1))]
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_auto_finance")
        assert [it["kind"] for it in batches[0]] == ["btc"]
        clock.return_value += timedelta(minutes=5)
        await call(app, "run_auto_finance")
        assert [it["kind"] for it in batches[1]] == ["news"]
        assert news.call_args.kwargs["start"] <= START - timedelta(minutes=5)
        clock.return_value += timedelta(minutes=5)
        assert (await call(app, "run_auto_finance"))["status"] == "skipped"
        assert len(batches) == 2


async def test_task_controls_both_tools_and_retry_dedup(tmp_path, feeds, monkeypatch):
    news, _ = feeds
    news.return_value = [article(1, title="BTC 上涨")]
    note = tmp_path / "plugin/auto-finance/SUMMARY.md"
    note.parent.mkdir(parents=True)
    note.write_text("旧报价\n用户备注\n")
    task = tmp_path / "agents/plugin/auto-finance/TASK.md"
    seen = []

    async def review(query, options):
        args = options["injected_job_kwargs"]
        assert query == task.read_text()
        seen.append(await call(app, "reminder_outbox", include_read_hours=24, **args))
        if not seen[-1]:
            patch = f"*** Begin Patch\n*** Update File: {TARGET}\n@@\n-旧报价\n+最新决议\n*** End Patch"
            await call(app, "apply_patch", patch=patch, **args)
            assert not (
                await invoke(app, "update_frontmatter", path=TARGET, key="description", value="金融观察", **args)
            ).success
        await call(
            app,
            "reminder_outbox",
            action="add",
            priority="P1",
            content="自定义观察达到任务要求的 1%",
            **args,
        )

    async with application(tmp_path) as app:
        default = await call(app, "manage_agent", action="get_task", agent_name="auto-finance")
        assert "金融和 AI" in default["task"] and not task.exists()
        assert "{memory_dir}" in default["task"] and "{current_time}" not in default["task"]
        await call(app, "manage_agent", action="update_task", agent_name="auto-finance", task="涨幅超过 1% 时提醒我。")
        reviewer(app, review=review)
        inbox = await app.component("inbox", "auto-finance")
        monkeypatch.setattr(inbox, "ack", AsyncMock(side_effect=OSError("interrupted")))
        assert not (await invoke(app, "run_auto_finance")).success
        assert await inbox.has_pending()
        assert "最新决议\n用户备注" == note.read_text().strip()
        assert not seen[0]
    async with application(tmp_path) as app:
        assert task.read_text() == "涨幅超过 1% 时提醒我。"
        await call(
            app,
            "manage_agent",
            action="update_task",
            agent_name="auto-finance",
            task="重试同一次自定义观察，保留提醒原文。",
        )
        reviewer(app, review=review)
        await call(app, "run_auto_finance")
        notices = await call(app, "reminder_inbox", action="list")
        assert len(notices) == 1 and notices == seen[1]
        assert notices[0]["source"] == "auto-finance"
        assert await call(app, "manage_agent", action="reset_task", agent_name="auto-finance") == default
        assert not task.exists()
        assert not await (await app.component("inbox", "auto-finance")).has_pending()


async def test_unread_batch_is_not_acknowledged(tmp_path, feeds):
    news, btc = feeds
    news.return_value = [article(1)]
    async with application(tmp_path) as app:
        wrapper = await app.component("agent_wrapper")
        wrapper.reply = AsyncMock(return_value={"status": "completed"})
        result = await invoke(app, "run_auto_finance")
        assert not result.success and result.metadata["error"]["code"] == "agent_failed"
        assert wrapper.reply.await_count == 3
        assert news.await_count == btc.await_count == 1
        assert await (await app.component("inbox", "auto-finance")).has_pending()
        batches = reviewer(app)
        await call(app, "run_auto_finance")
        assert batches[0][0]["news_id"] == "1"


async def test_same_source_revision_is_new_but_same_version_is_consumed_once(tmp_path, clock, feeds):
    news, _ = feeds
    row = article(1)
    news.return_value = [row]
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_auto_finance")
        clock.return_value += timedelta(minutes=5)
        news.return_value = [
            row,
            article(2, title="另一条改标题的快讯", stamp=clock.return_value - timedelta(minutes=1)),
        ]
        await call(app, "run_auto_finance")
        clock.return_value += timedelta(minutes=5)
        news.return_value = [
            news.return_value[1] | {"modified_at": clock.return_value.isoformat(), "content": "更正公告"}
        ]
        await call(app, "run_auto_finance")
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
        await call(app, "run_auto_finance")
        # More than a page arrives late, inside the two-minute overlap.
        rows.extend(article(i) for i in range(1, 22))
        for _ in range(2):
            clock.return_value += timedelta(minutes=5)
            await call(app, "run_auto_finance")
        assert [r["news_id"] for batch in batches for r in batch if r["kind"] == "news"] == list(map(str, range(22)))


def bulletin(source, i=1, stamp=START):
    row = {"news_id": str(i), "title": "release", "url": f"https://example.org/{source}/{i}"}
    if source == "fomc_calendar":
        return {**row, "scheduled_at": "2026-06-02", "time_precision": "day"}
    if source == "nbs_calendar":
        return {**row, "scheduled_at": "2026-06-01T12:40:00+08:00", "time_precision": "minute"}
    published = stamp.date() if source == "hkma" else stamp
    return {
        **row,
        "published_at": published.isoformat(),
        "time_precision": "day" if source == "hkma" else "second",
        "content": "",
    }


@pytest.mark.parametrize("sqlite", [False, True])
async def test_every_feed_uses_host_storage_and_resumes(tmp_path, clock, feeds, monkeypatch, sqlite):
    monkeypatch.chdir(tmp_path)
    alerts, btc = feeds
    # Match the provider's query range when a story leaves the overlap window.
    story = article(1)
    published = datetime.fromisoformat(story["published_at"])
    alerts.side_effect = lambda *, start, end: [story] if start <= published < end else []
    polls = rolling.download
    polls.side_effect = lambda source: [bulletin(source)]
    minute_counts = []

    async def bars(start, end, *, daily):
        if daily:
            assert end.hour == 0 and end - start == timedelta(days=2)
            return [candle(100, start), candle(105, start + timedelta(days=1))]
        count = (end - start) // timedelta(minutes=1)
        minute_counts.append(count)
        return [{"close": Decimal(100 if i == 0 else 102)} for i in range(count)]

    history = AsyncMock(side_effect=bars)
    oil = AsyncMock(return_value=[{"trade_date": START.date() - timedelta(days=3), "close": Decimal(61)}])
    monkeypatch.setattr(prices, "history", history)
    monkeypatch.setattr(prices, "wti", oil)
    monkeypatch.setenv("FINANCE_METALS_ENABLED", "1")
    monkeypatch.setenv("GOLD_API_KEY", "test-history-token")

    async def daily(symbol, day, admit):
        await admit()
        return {"open": 200, "low": 199, "high": 242, "close": 240}

    metals = AsyncMock(side_effect=daily)
    spot = AsyncMock(return_value={"quoted_at": START, "price": 241})
    monkeypatch.setattr(prices, "daily", metals)
    monkeypatch.setattr(prices, "spot", spot)
    async with application(tmp_path, sqlite=sqlite) as app:
        batch = reviewer(app)
        await call(app, "run_auto_finance")
        assert list(map(len, batch)) == [5, 4, 4, 4]
        first = [row for group in batch for row in group]
        events = [i for i in first if i["kind"] in ("news", "schedule")]
        assert {i["source"] for i in events} == set((await app.component("connector", "finance_sources")).feeds)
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
        for symbol in ("BTCUSDT", "WTI", "XAU", "XAG"):
            assert sum(any(item.get("symbol") == symbol for item in group) for group in batch) == 1
        assert sum(item["kind"] == "btc" for item in first) == 1
        inbox = await app.component("inbox", "auto-finance")
        state = await inbox.state()
        assert len(state["gold_requests"]) == 2
        assert "test-history-token" not in str(state)
        assert len(state["market"]["minutes"]["closes"]) == 1441
    assert not (tmp_path / "resource/market").exists()
    assert (tmp_path / "agents/plugin/auto-finance/inbox.json").is_file() is not sqlite
    assert (tmp_path / "plugin/auto-finance/SUMMARY.md").is_file() is not sqlite
    clock.return_value += timedelta(minutes=5)
    btc.return_value = candle(107)
    polls.reset_mock()
    async with application(tmp_path, sqlite=sqlite) as app:
        resumed = reviewer(app)
        await call(app, "run_auto_finance")
        assert [row["change_pct"] for group in resumed for row in group if row["kind"] == "btc"] == ["7"]
        polls.assert_awaited_once_with("nbs")
        assert minute_counts == [1441, 10]
        assert history.await_count == 3
        assert oil.await_count == 1 and metals.await_count == 2 and spot.await_count == 4
        polls.reset_mock()
        clock.return_value += timedelta(minutes=5)
        await call(app, "run_auto_finance")
        assert all(it["kind"] in ("market", "btc") for group in resumed for it in group)
        assert sorted(c.args[0] for c in polls.await_args_list) == ["chinanews", "fed", "nbs"]
        assert not await (await app.component("inbox", "auto-finance")).has_pending()
        assert not await call(app, "reminder_inbox", action="list")


async def test_news_overflow_age_revision_and_independent_errors(tmp_path, clock, feeds):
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

    rolling.download.side_effect = download
    async with application(tmp_path, sqlite=True) as app:
        batches = reviewer(app)
        await call(app, "run_auto_finance")
        assert list(map(len, batches)) == [5, 5, 5, 5, 1]
    fail = False
    clock.return_value += timedelta(minutes=5)
    async with application(tmp_path, sqlite=True) as app:
        batches = reviewer(app)
        await call(app, "run_auto_finance")
        assert [it["news_id"] for it in batches[0][:-1]] == ["21"]
        assert alerts.await_count == 1
        clock.return_value += timedelta(minutes=5)
        latest["content"] = "updated"
        await call(app, "run_auto_finance")
        assert [it["source"] for it in batches[1][:-1]] == ["fed", "ecb"]
        assert batches[1][0]["content"] == "updated"
        assert batches[1][0]["age_seconds"] == 600


async def test_no_false_24h_quote_and_history_quota_survives_restart(tmp_path, clock, feeds, monkeypatch):
    monkeypatch.setenv("FINANCE_METALS_ENABLED", "1")
    monkeypatch.setenv("GOLD_API_KEY", "fixture")
    monkeypatch.setattr(prices, "history", AsyncMock(return_value=[{"close": Decimal(1)}]))

    async def history(symbol, day, admit):
        await admit()
        raise TimeoutError

    monkeypatch.setattr(prices, "daily", history)
    monkeypatch.setattr(prices, "spot", AsyncMock(side_effect=TimeoutError()))
    for _ in range(2):
        async with application(tmp_path, sqlite=True) as app:
            batches = reviewer(app)
            for _ in range(3):
                await call(app, "run_auto_finance")
                clock.return_value += timedelta(minutes=5)
            assert all([it["kind"] for it in b] == ["btc"] for b in batches)
            state = await (await app.component("inbox", "auto-finance")).state()
    assert len(state["gold_requests"]) == 10


async def test_schedule_times_and_rescheduled_events(tmp_path, clock, feeds, monkeypatch):
    meeting = bulletin("fomc_calendar")

    async def download(source):
        return [meeting] if source == "fomc_calendar" else []

    rolling.download.side_effect = download
    oil = AsyncMock(return_value=[{"trade_date": START.date(), "close": Decimal("60")}])
    monkeypatch.setattr(prices, "wti", oil)
    async with application(tmp_path) as app:
        batches = reviewer(app)
        for hour, minute, expected in [(12, 30, 1), (20, 0, 1), (20, 5, 2)]:
            clock.return_value = START.replace(hour=hour, minute=minute)
            await call(app, "run_auto_finance")
            assert oil.await_count == expected
        meeting["scheduled_at"] = "2026-06-15"
        clock.return_value = START.replace(day=2, hour=6, minute=5)
        await call(app, "run_auto_finance")
        assert batches[-1][0]["scheduled_at"] == "2026-06-15"


@pytest.mark.parametrize("sqlite", [False, True])
@pytest.mark.parametrize("partial", [False, True])
async def test_rolling_feed_recovers_baseline_and_revisions(tmp_path, clock, feeds, sqlite, partial):
    old = bulletin("fed", 99, START - timedelta(hours=2))
    a = bulletin("fed", 1)
    b = bulletin("fed", 2, START + timedelta(minutes=10))
    pages = [[old, a], [b] if partial else [old, a, b], [b, a, old], [old, a | {"content": "revision"}, b]]
    deliveries = []
    for i, page in enumerate(pages):
        clock.return_value = START + timedelta(minutes=10 * i)
        rolling.download.side_effect = lambda source: page if source == "fed" else []
        async with application(tmp_path, sqlite=sqlite) as app:
            batches = reviewer(app)
            await call(app, "run_auto_finance")
            deliveries.append([r["news_id"] for batch in batches for r in batch if r.get("source") == "fed"])
    assert deliveries == [["1"], ["2"], [], ["1"]]


async def test_rolling_backlog_survives_restart_and_failed_source(tmp_path, clock, feeds):
    rows = [bulletin("fed", i) for i in range(4)]
    rolling.download.side_effect = lambda source: rows if source == "fed" else [bulletin("ecb", 1)]

    async def collect(app):
        feed = await app.component("connector", "finance_sources")
        feed.feeds = ("fed", "ecb")
        await feed.store.collect(feed, page_size=2)
        return (await feed.store.state())["cursors"][feed.name]

    async with application(tmp_path) as app:
        cursor = await collect(app)
        assert len(cursor["backlog"]) == 3
        assert len(cursor["feeds"]["fed"]["seen"]) == 4
    clock.return_value += timedelta(minutes=30)
    async with application(tmp_path) as app:
        assert len((await collect(app))["backlog"]) == 1
        assert not (await collect(app))["backlog"]
        assert rolling.download.await_count == 2

        async def unavailable(source):
            if source == "fed":
                raise TimeoutError
            return [bulletin("ecb", 1), bulletin("ecb", 2)]

        rolling.download.side_effect = unavailable
        updated = await collect(app)
        assert updated["feeds"]["fed"] == cursor["feeds"]["fed"]
        assert len(updated["feeds"]["ecb"]["seen"]) == 2
        rolling.download.side_effect = lambda source: rows[::-1] if source == "fed" else []
        assert not (await collect(app))["backlog"]
        batches = reviewer(app)
        await call(app, "run_auto_finance")
        actual = [(r["source"], r["news_id"]) for batch in batches for r in batch if r["kind"] == "news"]
        assert actual == [("fed", str(i)) for i in range(4)] + [("ecb", "1"), ("ecb", "2")]


async def test_capacity_failure_keeps_the_whole_previous_page(tmp_path, monkeypatch, clock, feeds):
    from reme.core.schema.file_system_error import FileSystemError

    async with application(tmp_path) as app:
        feed = await app.component("connector", "finance_sources")
        feed.feeds = ("fed",)
        rolling.download.return_value = [bulletin("fed", 1)]
        assert await feed.store.collect(feed) == 1
        prior = await feed.store.state()
        clock.return_value += timedelta(minutes=10)
        rolling.download.return_value = [bulletin("fed", i) for i in range(1, 30)]
        fs = feed.store.file_system
        with monkeypatch.context() as patch:
            patch.setattr(fs, "limits", fs.limits.model_copy(update={"max_file_bytes": 2048}))
            with pytest.raises(FileSystemError, match="max_file_bytes"):
                await feed.store.collect(feed)
        assert await feed.store.state() == prior
        assert await feed.store.collect(feed) == 20


async def test_feed_retention_uses_observation_and_scheduled_dates(feeds):
    feed = connector.FinanceConnector(feeds=["fed"])
    row = bulletin("fed", 1)
    rolling.download.return_value = [row]
    _, prior = await feed.poll("fed", {}, START, 1, [])
    rolling.download.return_value = [bulletin("fed", 2)]
    items, state = await feed.poll("fed", prior, START + timedelta(minutes=70), 1, [])
    assert [item["news_id"] for item in items] == ["2"]
    assert list(state["seen"]) == ["2"] and list(prior["seen"]) == ["1"]

    _, daily = connector.changes("hkma", [bulletin("hkma")], {}, START)
    _, daily = connector.changes("hkma", [], daily, START + timedelta(hours=3))
    assert "1" in daily["seen"]
    assert not connector.changes("hkma", [], daily, START + timedelta(days=1))[1]["seen"]

    event = bulletin("fomc_calendar") | {"scheduled_at": "2026-06-07"}
    _, calendar = connector.changes("fomc_calendar", [event], {}, START)
    _, calendar = connector.changes("fomc_calendar", [], calendar, START + timedelta(days=3))
    assert "1" in calendar["seen"]
    assert connector.changes("fomc_calendar", [event], calendar, START + timedelta(days=4))[0] == []
    assert not connector.changes("fomc_calendar", [], calendar, START + timedelta(days=7))[1]["seen"]
