"""Restore paginated ModelScope history using the native SDK and a loopback model."""

import asyncio
from contextlib import asynccontextmanager
import shutil

import pytest

from reme.components.agent_wrapper import CodexAgentWrapper
from reme.components.codex_app_server import SdkCodexAppServer
from reme.core.context import ApplicationContext
from reme.enumeration import ComponentEnum


@pytest.mark.asyncio
async def test_cold_restore_projects_native_history_before_the_first_read(tmp_path, local_responses):
    """Read the full archived parent and its fork before performing any new inference."""
    snapshots = pytest.importorskip("deploy.modelscope.rollout_snapshots")
    base_url, requests = local_responses
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "container" / "codex"

    @asynccontextmanager
    async def worker():
        context = ApplicationContext(workspace_dir=str(workspace))
        server = SdkCodexAppServer(
            name="default",
            app_context=context,
            codex_home=str(home),
            auth_mode="api_key",
            api_key="local-stub",
            base_url=base_url,
        )
        server.bind_history_store(snapshots.RolloutSnapshots(home, workspace / "metadata/codex-snapshots"))
        context.components = {ComponentEnum.CODEX_APP_SERVER: {"default": server}}
        async with server, CodexAgentWrapper(app_context=context, model="probe", cwd=".") as wrapper:
            yield wrapper, server

    async with asyncio.timeout(60):
        async with worker() as (wrapper, server):
            parent = await wrapper.create_session()
        shutil.rmtree(home)
        async with worker() as (wrapper, server):
            result = await wrapper.reply("original task", resume=parent)
            assert result["session_id"] == parent
            fork = await wrapper.create_session(resume=parent, fork_session=True)
            await wrapper.append_session(fork, "task reminder", message_id="reminder")
            client = await server._get_client()  # pylint: disable=protected-access
            await client.thread_archive(parent)
            await server.confirm_history(parent)
        shutil.rmtree(home)
        async with worker() as (wrapper, server):
            assert "archived_sessions" in (await wrapper.get_session_path(parent)).parts
            expected = ["original task", "Done"]
            assert [m.content for m in (await wrapper.read_session(parent)).messages] == expected
            await wrapper.append_session(fork, "task reminder", message_id="reminder")
            assert [m.content for m in (await wrapper.read_session(fork)).messages] == [*expected, "task reminder"]
            assert len(requests) == 1
            assert (await wrapper.reply("continue task", resume=fork))["session_id"] == fork
            assert len(requests) == 2
