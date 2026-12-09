"""Crash recovery and native Codex requests for agent-local ReMe skills."""

import asyncio
from contextlib import AsyncExitStack
import json
import sys

import pytest

from reme import Application
from reme.components.proactive.runtime import ProactiveAgentRuntime
from reme.core.context import ApplicationContext


@pytest.mark.asyncio
async def test_generated_skill_recovers_after_owner_process_exits(tmp_path):
    """A later run can replace the unfinished render left by a killed process."""
    script = """
import asyncio
import os
import sys
from reme.components.proactive.runtime import ProactiveAgentRuntime
from reme.core.context import ApplicationContext

async def crash():
    runtime = ProactiveAgentRuntime(name="monitor", agent_type="event", skills=["proactive-record", "manage-notebook"],
                                    agent_wrapper=None, notification_target=None,
                                    app_context=ApplicationContext(workspace_dir=sys.argv[1]))
    async with runtime, runtime.skills.use(daily_dir="daily", record_path="daily/old.md"):
        os._exit(0)

asyncio.run(crash())
"""
    process = await asyncio.create_subprocess_exec(sys.executable, "-c", script, str(tmp_path))
    try:
        async with asyncio.timeout(90):
            assert await process.wait() == 0
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    runtime = ProactiveAgentRuntime(
        name="monitor",
        agent_type="event",
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        agent_wrapper=None,
        notification_target=None,
    )
    path = tmp_path / runtime.session_options()["skills"][0]["path"]
    orphan = path.parents[1] / "manage-notebook/SKILL.md"
    assert orphan.is_file() and "daily/old.md" in path.read_text()
    # The next process binds only the record skill.
    config = runtime.files.read_json(runtime.config_path, None)
    config["skills"] = ["proactive-record"]
    runtime.files.write_json(runtime.config_path, config)
    async with (
        runtime,
        runtime.skills.use(daily_dir="daily", record_path="daily/new.md"),
    ):
        assert not orphan.exists()
        content = path.read_text()
        assert "daily/new.md" in content and "daily/old.md" not in content
    assert not path.exists()


@pytest.mark.asyncio
async def test_only_selected_reme_skill_is_sent_to_codex(tmp_path, local_responses):
    """Observe requests from the packaged SDK while two agents share one workspace."""
    base_url, requests = local_responses
    app = Application(
        workspace_dir=str(tmp_path),
        language="en",
        reme_agent_dir="agents data",
        service={"backend": "cli"},
        enable_logo=False,
        log_to_file=False,
        log_to_console=False,
        components={
            "codex_app_server": {
                "default": {
                    "backend": "sdk",
                    "api_key": "local-stub",
                    "base_url": base_url,
                    "codex_home": str(tmp_path / ".codex"),
                },
            },
            "agent_wrapper": {"default": {"backend": "codex", "model": "probe"}},
            "agent_runtime": {
                "Remy": {"backend": "chat", "skills": ["manage-notebook"]},
                "monitor": {
                    "backend": "proactive",
                    "agent_type": "event",
                    "skills": ["manage-connector"],
                },
            },
        },
    )
    async with asyncio.timeout(60), app, AsyncExitStack() as uses:
        for name in ("Remy", "monitor"):
            runtime = app.context.components["agent_runtime"][name]
            if name == "Remy":
                session_id = await runtime.ensure_session()
            else:
                await uses.enter_async_context(runtime.skills.use())
                session_id = await runtime.ensure_session(new=True)
            options = runtime.session_options()
            reply = await runtime.agent_wrapper.reply("Proceed.", resume=session_id, **options)
            assert reply["status"] == "completed"
            (skill,) = options["skills"]
            payload = json.dumps(requests[-1], ensure_ascii=False)
            assert skill["path"] in payload and "## ReMe Skills" in payload
            assert skill["description"] in payload
            other = "monitor" if name == "Remy" else "Remy"
            assert skill["path"].startswith(f"agents data/{name}/skills/")
            assert f"agents data/{other}/skills/" not in payload
            heading = (tmp_path / skill["path"]).read_text().split("---", 2)[-1].strip().splitlines()[0]
            assert heading not in payload
        reply = await runtime.agent_wrapper.reply("Proceed.", skills=[])
        assert reply["status"] == "completed" and "## ReMe Skills" not in json.dumps(requests[-1])
        # A read-only follow-up and notification fork use the same history with a different binding.
        wrapper = runtime.agent_wrapper
        source = await wrapper.reply("Writable parent.", **options)
        assert source["status"] == "completed"
        parent_id = source["session_id"]
        for fork in (False, True):
            result = await wrapper.reply(
                "Read-only question.",
                resume=parent_id,
                skills=[],
                sandbox="read-only",
                fork_session=fork,
                ephemeral=fork,
            )
            assert result["status"] == "completed", result["error"]
            payload = json.dumps(requests[-1], ensure_ascii=False)
            assert "Writable parent." in payload
            assert skill["path"] not in payload and "## ReMe Skills" not in payload
            assert "*** Begin Patch" not in payload
        restored = await wrapper.reply("Writable again.", resume=parent_id, **options)
        assert restored["status"] == "completed"
        payload = json.dumps(requests[-1], ensure_ascii=False)
        assert skill["path"] in payload and "*** Begin Patch" in payload
    assert not list((tmp_path / "agents data").rglob("SKILL.md"))
    assert not (tmp_path / ".agents/skills").exists()
