"""Restore paginated ModelScope history using the native SDK and a loopback model."""

import asyncio
from contextlib import asynccontextmanager
import shutil

import pytest

from reme.components.agent_wrapper import CodexAgentWrapper
from reme.components.codex_app_server import SdkCodexAppServer
from reme.core.context import ApplicationContext
from reme.enumeration import ComponentEnum
from deploy.workspace_snapshots import DirectorySnapshotStore, WorkspaceSnapshots, recovery_plan, restored_threads


@pytest.mark.asyncio
async def test_cold_restore_projects_native_history_before_the_first_read(tmp_path, local_responses):
    """Read the full archived parent and its fork before performing any new inference."""
    pytest.importorskip("fcntl")
    base_url, requests = local_responses
    workspace = tmp_path / "workspace"

    @asynccontextmanager
    async def worker(*, rebuild=True):
        snapshots = WorkspaceSnapshots(workspace, DirectorySnapshotStore(tmp_path / "backup", lambda _path: None))
        snapshots.restore()
        context = ApplicationContext(workspace_dir=str(workspace))
        server = SdkCodexAppServer(
            name="default",
            app_context=context,
            codex_home=".codex",
            auth_mode="api_key",
            api_key="local-stub",
            base_url=base_url,
            # Keep background marketplace sync out of this local history recovery test.
            config_overrides=["features.plugins=false"],
        )
        if rebuild:
            server.rebuild_history_on_start(restored_threads(workspace))
        context.components = {ComponentEnum.CODEX_APP_SERVER: {"default": server}}
        async with server, CodexAgentWrapper(app_context=context, model="probe", cwd=".") as wrapper:
            if rebuild:
                recovery_plan(workspace).unlink(missing_ok=True)
            yield snapshots, wrapper, server

    async with asyncio.timeout(60):
        async with worker() as (snapshots, wrapper, _server):
            parent = await wrapper.create_session()
            snapshots.sync()
        shutil.rmtree(workspace)
        async with worker() as (snapshots, wrapper, server):
            result = await wrapper.reply("original task", resume=parent)
            assert result["session_id"] == parent
            fork = await wrapper.create_session(resume=parent, fork_session=True)
            await wrapper.append_session(fork, "task reminder", message_id="reminder")
            client = await server._get_client()  # pylint: disable=protected-access
            await client.thread_archive(parent)
            snapshots.sync()
        shutil.rmtree(workspace)
        async with worker(rebuild=False) as (_snapshots, _wrapper, server):
            client = await server._get_client()  # pylint: disable=protected-access
            await client.thread_unarchive(parent)
            assert (parent, False, True) in restored_threads(workspace)
        async with worker() as (_snapshots, wrapper, _server):
            assert "archived_sessions" in (await wrapper.get_session_path(parent)).parts
            expected = ["original task", "Done"]
            assert [m.content for m in (await wrapper.read_session(parent)).messages] == expected
            await wrapper.append_session(fork, "task reminder", message_id="reminder")
            assert [m.content for m in (await wrapper.read_session(fork)).messages] == [*expected, "task reminder"]
            assert len(requests) == 1
            assert (await wrapper.reply("continue task", resume=fork))["session_id"] == fork
            assert len(requests) == 2
