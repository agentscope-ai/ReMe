"""Task status provides the path used by the standard workspace editor."""

import os

import pytest

from .proactive_helpers import running_system


@pytest.mark.asyncio
async def test_task_status_path_supports_workspace_read_and_save(tmp_path):
    """The task pane and Agent receive the same editable path with version protection."""
    async with running_system(tmp_path) as (manager, context, wrapper):
        await manager.create({"agent_type": "event", "agent_name": "monitor", "task_description": "Original\n"})
        jobs = context.jobs
        status = await jobs["manage_proactive_runtime"](action="status", agent_name="monitor")
        assert status.success
        path = status.answer["task_path"]
        assert path == "reme_agents/monitor/TASK.md"
        agents = (await jobs["list_agents"]()).answer["items"]
        assert next(agent["task_path"] for agent in agents if agent["agent_name"] == "monitor") == path

        opened = await jobs["load_file"](path=path)
        assert opened.success and opened.answer == "Original\n"
        saved = await jobs["save_file"](
            path=path,
            content="# Task\n\n保留原样。\n",
            expected_mtime=opened.metadata["mtime"],
        )
        assert saved.success and saved.metadata["mtime"]
        target = tmp_path / path
        assert target.read_text() == "# Task\n\n保留原样。\n"

        target.write_text("External edit\n")
        os.utime(target, (target.stat().st_atime, target.stat().st_mtime + 10))
        conflict = await jobs["save_file"](
            path=path,
            content="Do not overwrite",
            expected_mtime=saved.metadata["mtime"],
        )
        assert not conflict.success and conflict.metadata["code"] == "file_conflict"
        assert target.read_text() == "External edit\n"
        assert not wrapper.turns


@pytest.mark.asyncio
async def test_status_and_workspace_editor_keep_task_path_permissions(tmp_path):
    """Status rejects unavailable tasks and the file jobs enforce their workspace scope."""
    async with running_system(tmp_path) as (manager, context, _):
        await manager.create({"agent_type": "event", "agent_name": "monitor", "task_description": "Original"})
        status = context.jobs["manage_proactive_runtime"]
        for agent_name in ("Remy", "missing"):
            assert not (await status(action="status", agent_name=agent_name)).success
        ready = await status(action="status", agent_name="monitor")
        assert ready.success
        path = ready.answer["task_path"]
        assert not (await context.jobs["load_file"](path=path, _allowed_paths=["daily"])).success

        target = tmp_path / path
        outside = tmp_path.parent / f"{tmp_path.name}-outside.md"
        outside.write_text("Outside")
        target.unlink()
        target.symlink_to(outside)
        try:
            assert not (await status(action="status", agent_name="monitor")).success
            assert not (await context.jobs["load_file"](path=path)).success
            assert outside.read_text() == "Outside"
        finally:
            outside.unlink()
        target.unlink()
        target.write_text("Original")
        await manager.delete("monitor")
        assert not (await status(action="status", agent_name="monitor")).success
