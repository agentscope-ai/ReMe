import asyncio
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from reme.components.file_system.shell import commands
from reme.components.file_system.shell.registry import parse_command
from reme.schema.shell import ShellRequest


@pytest.mark.asyncio
@pytest.mark.parametrize("option", ["-u", "--utc", "--universal"])
async def test_date_utc_formats_are_portable(filesystem, scope, monkeypatch, option):
    instant = datetime(2026, 12, 5, 3, 4, 5, tzinfo=timezone.utc)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz)

    monkeypatch.setattr(commands, "datetime", FixedDatetime)
    result = await filesystem.shell(
        ShellRequest(cmd=f"date {option} '+%Y-%m-%d %H:%M:%S UTC|%F|%T|%R|%z|%Z|%s|%e|%%|%n%t'"), scope=scope
    )
    assert result.exit_code == 0, result
    assert result.stdout == (
        f"2026-12-05 03:04:05 UTC|2026-12-05|03:04:05|03:04|+0000|UTC|{int(instant.timestamp())}| 5|%|\n\t\n"
    )
    assert result.model_dump(mode="json")["changed_paths"] == []


@pytest.mark.asyncio
async def test_date_reads_the_clock_and_pipes_through_registered_commands(filesystem, scope):
    before = int(time.time())
    result = await filesystem.shell(ShellRequest(cmd="date -u +%s | tr -d '\\n'"), scope=scope)
    assert result.exit_code == 0 and before <= int(result.stdout) <= int(time.time())
    result = await filesystem.shell(ShellRequest(cmd="date +"), scope=scope)
    assert result.exit_code == 0 and result.stdout == "\n"
    result = await filesystem.shell(ShellRequest(cmd="date"), scope=scope)
    assert result.exit_code == 0 and len(result.stdout.split()) >= 5


@pytest.mark.parametrize(
    "values,seconds",
    [
        (["30"], 30),
        ([".5"], 0.5),
        (["+1.5s"], 1.5),
        (["1m", "30s"], 90),
        (["0.5h", "1d"], 88200),
        (["1e-3", "0s"], 0.001),
    ],
)
def test_sleep_duration_units_and_sums(values, seconds):
    assert commands.sleep_seconds(parse_command("sleep", values)) == seconds


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cmd",
    [
        "date -s 2026-01-01",
        "date --date yesterday",
        "date 20261205",
        "date +%Q",
        "date +%",
        "date +%-d",
        "date +%:z",
        "date +%Y +%m",
        "sleep",
        "sleep -- -1",
        "sleep nan",
        "sleep inf",
        "sleep 1e999",
        "sleep 1ms",
    ],
)
async def test_bad_time_commands_fail_preflight_before_mutation(filesystem, scope, cmd):
    result = await filesystem.shell(ShellRequest(cmd=f"printf changed > remefs://digest/bad; {cmd}"), scope=scope)
    assert result.exit_code == 2 and result.error["code"] == "invalid_arguments"
    assert not (filesystem.workspace_path / "digest/bad").exists()
    assert result.model_dump(mode="json")["changed_paths"] == []


@pytest.mark.asyncio
async def test_sleep_waits_then_continues(filesystem, scope):
    started = time.perf_counter()
    result = await filesystem.shell(ShellRequest(cmd="sleep 0.02; echo awake"), scope=scope)
    assert result.exit_code == 0 and result.stdout == "awake\n"
    assert time.perf_counter() - started >= 0.02


@pytest.mark.asyncio
async def test_sleep_waits_for_the_remainder_after_an_early_wakeup(filesystem, scope, monkeypatch):
    elapsed = 0.0
    waits = []

    async def sleep(delay):
        nonlocal elapsed
        waits.append(delay)
        elapsed += min(delay, 0.016)

    monkeypatch.setattr(commands, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    monkeypatch.setattr(commands, "asyncio", SimpleNamespace(sleep=sleep))
    result = await filesystem.shell(ShellRequest(cmd="sleep 0.02; echo awake"), scope=scope)
    assert result.exit_code == 0 and result.stdout == "awake\n"
    assert waits == pytest.approx([0.02, 0.004])


@pytest.mark.asyncio
@pytest.mark.parametrize("signal", ["timeout", "stop", "cancel", "close"])
async def test_sleep_is_async_and_interruptible(filesystem, scope, signal):
    stop = asyncio.Event()
    task = asyncio.create_task(
        filesystem.shell(
            ShellRequest(
                cmd="sleep 30; printf bad > remefs://digest/late",
                execution_timeout=0.1 if signal == "timeout" else 35,
            ),
            scope=scope.with_stop_event(stop),
        )
    )
    await asyncio.sleep(0.01)
    other = await filesystem.shell(ShellRequest(cmd="echo ready"), scope=scope)
    assert other.exit_code == 0 and other.stdout == "ready\n"
    if signal == "stop":
        stop.set()
    elif signal == "cancel":
        task.cancel()
    elif signal == "close":
        await filesystem.close()
    if signal == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
    else:
        result = await asyncio.wait_for(task, 1)
        assert result.exit_code == (124 if signal == "timeout" else 130)
        assert result.error["code"] == ("timeout" if signal == "timeout" else "cancelled")
    assert not (filesystem.workspace_path / "digest/late").exists()
    assert not filesystem._active
