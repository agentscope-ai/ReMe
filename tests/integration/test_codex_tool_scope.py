"""A Codex callback belongs to one SDK process, native thread and confirmed turn."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from reme_app.components.codex_app_server import sdk
from reme_app.core import Caller
from reme_app.core.access import current_caller
from reme_app.steps.system import VersionStep


async def test_codex_resumed_turn_uses_current_caller(codex, monkeypatch):
    make_app, _ = codex
    version = ("reme_version", {})
    app = make_app(version, None, version, wrappers={"default": {"job_tools": ["version"]}})
    callers = []
    original = VersionStep.execute

    async def record(self, ctx):
        callers.append(ctx.app._caller())
        return await original(self, ctx)

    monkeypatch.setattr(VersionStep, "execute", record)
    expected = [Caller("alice", "ws"), Caller("alice", "http")]
    async with asyncio.timeout(60), app:
        wrapper = await app.component("agent_wrapper")
        session = None
        for caller in expected:
            token = current_caller.set(caller)
            try:
                reply = await wrapper.reply("Get the version.", resume=session)
                assert reply["status"] == "completed"
                if session:
                    assert reply["session_id"] == session
                session = reply["session_id"]
                assert current_caller.get() == caller
            finally:
                current_caller.reset(token)
            state = wrapper.app_server._threads[session]
            assert not state.jobs and not state.turn_id
        token = current_caller.set(Caller("bob", "ws"))
        try:
            with pytest.raises(PermissionError):
                await wrapper.reply("Get the version.", resume=session)
            with pytest.raises(PermissionError):
                await wrapper.create_session(resume=session, fork_session=True)
            with pytest.raises(PermissionError):
                await wrapper.get_session_path(session)
        finally:
            current_caller.reset(token)
    assert callers == expected


async def test_codex_callbacks_expire_before_interrupt(monkeypatch):
    """Exercise the SDK reader thread while two conversations share one client."""
    server = sdk.SdkCodexAppServer()
    sync = SimpleNamespace(_approval_handler=None)
    client = SimpleNamespace(_client=SimpleNamespace(_sync=sync))
    server._codex = client
    server._attach_tool_handler(client)
    started = asyncio.Event()
    interrupted = asyncio.Event()
    calls = []

    monkeypatch.setattr(sdk, "tool_content", lambda result: ("ok", []))

    def request(thread_id, turn_id):
        return {"threadId": thread_id, "turnId": turn_id, "tool": "operation", "arguments": {}}

    async def callback(params):
        return await asyncio.to_thread(sync._approval_handler, "item/tool/call", params)

    async def interrupt():
        assert not (await callback(request("a", "one")))["success"]
        interrupted.set()

    def thread(key, job, turn):
        async def invoke(arguments):
            assert arguments == {}
            calls.append(job)
            if job == "first":
                started.set()
                await asyncio.Future()
            return SimpleNamespace(success=True)

        server._threads[key] = sdk._ThreadState(jobs={"operation": SimpleNamespace(invoke=invoke)})
        return SimpleNamespace(id=key, turn=AsyncMock(return_value=turn))

    a = thread("a", "first", SimpleNamespace(id="one", interrupt=interrupt))
    b = thread("b", "second", SimpleNamespace(id="two", interrupt=AsyncMock()))
    async with asyncio.timeout(5), server.turn(b, "second"):
        assert not (await callback(request("a", "one")))["success"]
        assert not (await callback(request("b", "one")))["success"]
        assert not (await callback({"threadId": "b", "tool": "operation", "arguments": {}}))["success"]
        assert not (await server._tool_call(object(), request("b", "two")))["success"]
        with pytest.raises(asyncio.CancelledError):
            async with server.turn(a, "first"):
                blocked = asyncio.create_task(callback(request("a", "one")))
                await started.wait()
                raise asyncio.CancelledError
        assert interrupted.is_set()
        assert not (await blocked)["success"]
        assert (await callback(request("b", "two")))["success"]
        a.turn.return_value = SimpleNamespace(id="three", interrupt=AsyncMock())
        async with server.turn(a, "resumed"):
            assert not (await callback(request("a", "one")))["success"]
    assert not (await callback(request("b", "two")))["success"]
    assert calls == ["first", "second"]


async def test_cancelling_one_real_callback_keeps_shared_codex_running(codex, monkeypatch):
    make_app, _ = codex
    app = make_app(("reme_version", {}), wrappers={"default": {"job_tools": ["version"]}})
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def wait(self, ctx):
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    monkeypatch.setattr(VersionStep, "execute", wait)
    async with asyncio.timeout(30), app:
        wrapper = await app.component("agent_wrapper")
        request = asyncio.create_task(wrapper.reply("Get the version."))
        await started.wait()
        client = wrapper.app_server._codex
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert stopped.is_set()
        assert (await wrapper.reply("Continue."))["status"] == "completed"
        assert wrapper.app_server._codex is client


async def test_application_and_standalone_codex_without_business_modules(tmp_path, codex):
    """Exercise the installed framework against the SDK stub without loading the host."""
    import sys

    _, requests = codex
    script = """
import asyncio, os, sys
from reme_app import Application
from reme_app.components.codex_app_server.sdk import SdkCodexAppServer
from reme_app.components.agent_wrapper.codex import CodexAgentWrapper
from reme_app.config import RuntimePlan

assert "reme" not in sys.modules
assert not {"agentscope", "claude_agent_sdk", "openai_codex"} & sys.modules.keys()
settings = {"api_key": "stub", "base_url": os.environ["LLM_BASE_URL"], "config_overrides": ["features.plugins=false"]}
components = {
    "codex_app_server": {"default": {"backend": "sdk", "settings": settings}},
    "agent_wrapper": {
        "default": {"backend": "codex", "settings": {"model": "gpt-5.2", "job_tools": ["version"]}}
    },
}

async def run():
    plan = Application.plan({"components": components})
    restored = RuntimePlan.restore(Application, plan.payload)
    async with Application(runtime_plan=restored) as app:
        wrapper = await app.component("agent_wrapper")
        assert (await wrapper.reply("Hello"))["result"] == "Done"
    async with SdkCodexAppServer(settings=settings) as server:
        async with CodexAgentWrapper(settings={"model": "gpt-5.2"}, refs={"app_server": server}) as wrapper:
            assert (await wrapper.reply("Hello"))["result"] == "Done"
        assert server.is_started
    assert not server.is_started
    assert not {"agentscope", "claude_agent_sdk", "reme.core", "reme.plugins"} & sys.modules.keys()

asyncio.run(run())
"""
    process = await asyncio.create_subprocess_exec(sys.executable, "-I", "-c", script, cwd=tmp_path)
    try:
        async with asyncio.timeout(60):
            assert await process.wait() == 0
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert [tool["name"] for tool in requests[0]["tools"]] == ["application_version"]
    assert not requests[1]["tools"]
