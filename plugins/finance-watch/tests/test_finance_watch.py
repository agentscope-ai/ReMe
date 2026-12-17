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


def reviewer(app, alerts=(), *, status="completed", write_note=False):
    wrapper = app.context.components["agent_wrapper"]["default"]
    batches = []

    async def reply(query, **kwargs):
        options = await wrapper._session_options(kwargs)
        assert "manage_reminder" not in options["job_tools"]
        assert wrapper.prompt.load_skill("record-skill") in query and "金融和 AI 观察" in query
        assert "reme_shell.cmd" not in query
        args = options["injected_job_kwargs"]
        batches.append((await call(app, "read_inbox", **args))["items"])
        if write_note:
            code = (
                f"p = {TARGET!r}\n"
                "s = reme.cat(p).text.replace('旧报价', '最新决议')\n"
                "reme.tee(p, stdin=s, expected_version=reme.stat(p).version)\n"
                "print(reme.stat(p).version)"
            )
            version = await call(app, "python", code=code, **args)
            await call(
                app,
                "update_frontmatter",
                path=TARGET,
                key="description",
                value="金融观察",
                expected_version=version.strip(),
                **args,
            )
        return {"status": status, "structured_output": {"alerts": list(alerts)}}

    wrapper.reply = reply
    return batches


def article(i, *, title="央行公布利率决议", stamp=START - timedelta(minutes=1)):
    return dict(
        news_id=str(i),
        title=title,
        content=title,
        url=f"https://www.cls.cn/detail/{i}",
        published_at=stamp.isoformat(),
        modified_at=stamp.isoformat(),
    )


def alert(i, **fields):
    return (
        dict(
            news_id=str(i),
            category="major_finance",
            event_key="20260601|央行|利率决议",
            confirmed=True,
            broad_impact=True,
            impact="融资成本下调",
        )
        | fields
    )


def candle(price, day=START):
    return dict(open_time=day.replace(hour=0, minute=0), open=Decimal(100), close=Decimal(price))


async def test_only_explicitly_enabled_and_disabled_stops_polling(tmp_path, clock, monkeypatch):
    fetch = AsyncMock(return_value=[])
    monkeypatch.setattr(ClsNewsDownloadStep, "download", fetch)
    async with application(tmp_path, enabled=False) as app:
        assert "finance_cls" not in app.context.components["connector"]
    async with application(tmp_path) as app:
        assert isinstance(app.context.components["connector"]["finance_cls"], BaseConnector)
        assert not any("finance" in name for name in visible_jobs(app.context))
        await call(app, "manage_agent", action="disable", agent_name="finance_watch")
        await call(app, "collect_finance_cls")
        fetch.assert_not_awaited()
        await call(app, "manage_agent", action="enable", agent_name="finance_watch")
        assert (await call(app, "collect_finance_cls"))["created"] == 0
        fetch.assert_awaited_once()
        assert (await call(app, "run_finance_watch"))["status"] == "skipped"
        clock.return_value += timedelta(days=1)
        assert (await call(app, "collect_finance_cls"))["created"] == 1
        batches = reviewer(app, [alert(1)])
        await call(app, "run_finance_watch")
        assert batches == [[{"kind": "cleanup"}]]
        assert not await call(app, "manage_reminder", action="list")


async def test_price_boundary_restart_and_next_day(tmp_path, clock, monkeypatch):
    fetch = AsyncMock(
        side_effect=[candle("105"), candle("95"), candle("105.01"), candle("94.99", START + timedelta(days=1))]
    )
    monkeypatch.setattr(BinanceKlinesDownloadStep, "download_daily", fetch)
    async with application(tmp_path) as app:
        for count in (0, 0, 1):
            assert (await call(app, "collect_finance_btc"))["created"] == count
        reviewer(app, [alert(1)], status="waiting")
        assert (await call(app, "run_finance_watch"))["status"] == "waiting"
        notices = await call(app, "manage_reminder", action="list")
        assert len(notices) == 1 and "+5.01%" in notices[0]["title"]
    async with application(tmp_path) as app:
        batches = reviewer(app)
        await call(app, "run_finance_watch")
        assert batches[0][0]["kind"] == "btc"
        assert (await call(app, "collect_finance_btc"))["created"] == 0
        assert await call(app, "manage_reminder", action="list") == notices
        clock.return_value += timedelta(days=1)
        assert (await call(app, "collect_finance_btc"))["created"] == 1
        await call(app, "run_finance_watch")
        notices = await call(app, "manage_reminder", action="list")
        assert len(notices) == 2 and "-5.01%" in notices[1]["title"]
        assert fetch.await_count == 4


async def test_corrections_cross_category_and_noise(tmp_path, clock, monkeypatch):
    note = tmp_path / "dream_global/finance/OVERVIEW.md"
    note.parent.mkdir(parents=True)
    note.write_text("---\ntopic_name: finance\ndescription: 观察\n---\n旧报价\n用户备注\n")
    rows = [article(1), article(2), article(3, title="BTC涨了3%"), article(4), article(5), article(6)]
    fetch = AsyncMock(return_value=rows)
    monkeypatch.setattr(ClsNewsDownloadStep, "download", fetch)
    async with application(tmp_path) as app:
        assert (await call(app, "collect_finance_cls"))["created"] == 6
        assert (await call(app, "collect_finance_cls"))["created"] == 0
        fetch.assert_awaited_once()
        recipient = app.context.components["inbox"]["remy"]
        recipient.wake = Mock()
        reviewer(
            app,
            [
                alert(1),
                alert(2, category="major_ai"),
                alert(3, event_key="btc"),
                alert(4, confirmed=False),
                alert(5, broad_impact=False),
                alert(6, category="major_ai", event_key="20260601|AI|新规"),
                alert(99),
            ],
            write_note=True,
        )
        await call(app, "run_finance_watch")
        notices = await call(app, "manage_reminder", action="list")
        assert len(notices) == recipient.wake.call_count == 2
        assert not (tmp_path / "connector_state/finance_cls").exists()
        box = app.context.components["inbox"]["finance_watch"]
        assert not (await box.state())["pages"]
        assert "金融观察" in note.read_text()
        assert "最新决议" in note.read_text() and "用户备注" in note.read_text()
        assert "旧报价" not in note.read_text()
        note.unlink()
        clock.return_value += timedelta(minutes=1)
        fetch.return_value = [rows[0] | {"title": "决议更新", "modified_at": START.isoformat()}, *rows[1:]]
        assert (await call(app, "collect_finance_cls"))["created"] == 1
        reviewer(app, [alert(1, event_key="changed")])
        await call(app, "run_finance_watch")
        assert await call(app, "manage_reminder", action="list") == notices
        assert recipient.wake.call_count == 2


async def test_same_second_and_interrupted_ack(tmp_path, clock, monkeypatch):
    fetch = AsyncMock(return_value=[article(i) for i in range(22)])
    monkeypatch.setattr(ClsNewsDownloadStep, "download", fetch)
    async with application(tmp_path) as app:
        assert (await call(app, "collect_finance_cls"))["created"] == 20
        inbox = app.context.components["inbox"]["finance_watch"]
        reviewer(app, [alert(1)])
        monkeypatch.setattr(inbox, "ack", AsyncMock(side_effect=OSError("interrupted")))
        assert not (await app.run_job("run_finance_watch")).success
        assert await inbox.has_pending()
    async with application(tmp_path) as app:
        batches = reviewer(app, [alert(1)])
        await call(app, "run_finance_watch")
        assert len(await call(app, "manage_reminder", action="list")) == 1
        assert (await call(app, "collect_finance_cls"))["created"] == 2
        await call(app, "run_finance_watch")
        assert [row["news_id"] for batch in batches for row in batch] == list(map(str, range(22)))


async def test_retry_delivery_without_relying_on_second_model_decision(tmp_path, clock, monkeypatch):
    monkeypatch.setattr(ClsNewsDownloadStep, "download", AsyncMock(return_value=[article(1)]))
    async with application(tmp_path) as app:
        await call(app, "collect_finance_cls")
        reviewer(app, [alert(1)])
        remy = app.context.components["inbox"]["remy"]
        monkeypatch.setattr(remy, "manage", AsyncMock(side_effect=OSError("notice failed")))
        assert not (await app.run_job("run_finance_watch")).success
        box = app.context.components["inbox"]["finance_watch"]
        assert (await box.state())["finance_pending"]
        assert await box.has_pending()
    async with application(tmp_path) as app:
        reviewer(app)
        await call(app, "run_finance_watch")
        assert len(await call(app, "manage_reminder", action="list")) == 1
        state = await app.context.components["inbox"]["finance_watch"].state()
        assert not state["pages"] and "finance_pending" not in state
