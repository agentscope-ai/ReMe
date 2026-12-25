"""Exhaustion suspends the timer without restarting initialization."""

import asyncio

import pytest

from reme.jobs import cron

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("expression", ["0 0 1 1 * 0 2021", "0 0 31 2 *", "0 0 1 1 * 0 2099"])
@pytest.mark.parametrize("last_fire", [False, True])
async def test_cron_remains_wakeable_after_timer(make_app, monkeypatch, expression, last_fire):
    step = {"backend": "fs_shell_step", "read_paths": ["project_dir"], "write_paths": ["project_dir"]}
    options = {
        "backend": "cron",
        "cron": expression,
        "wake_on": "tick",
        "init_steps": [step],
        "steps": [step],
    }
    app = make_app(jobs={"once": options})
    job = app.context.jobs["once"]
    run = job._run_phase
    phases = []
    waiting = asyncio.Event()
    next_fire = cron.next_cron_time

    def schedule(pattern, now):
        if last_fire and len(phases) == 1:
            return now
        waiting.set()
        return next_fire(pattern, now)

    async def record(phase, *args):
        result = await run(phase, *args, cmd=f"echo {phase} >> remefs://project/phases.md")
        assert result.success, result.answer
        phases.append(phase)
        return result

    monkeypatch.setattr(cron, "next_cron_time", schedule)
    monkeypatch.setattr(job, "_run_phase", record)
    async with app:
        job._launch()
        await asyncio.wait_for(waiting.wait(), 3)
        expected = ["init"] + ["scheduled"] * last_fire
        assert phases == expected
        waiting.clear()
        app.context.wake("tick")
        app.context.wake("tick")
        await asyncio.wait_for(waiting.wait(), 3)
        assert phases == expected + ["scheduled"]
    waiting.clear()
    async with app:
        job._launch()
        await asyncio.wait_for(waiting.wait(), 3)
        assert phases == expected + ["scheduled", "init"]
    assert (job.workspace_path / "project/phases.md").read_text().splitlines() == phases


async def test_invalid_cron_rejected_during_configuration(make_app):
    with pytest.raises(ValueError, match="Invalid cron expression"):
        make_app(jobs={"invalid": {"backend": "cron", "cron": "broken"}})
