"""Exercise the shared tool lifecycle without a model SDK."""

import asyncio
from contextlib import aclosing
from dataclasses import replace

import pytest
from reme_app import Application
from reme_app.components.agent_wrapper import BaseAgentWrapper
from reme_app.core import BoundTool, Caller
from reme_app.core.access import current_caller


def wrapper_for(app, **settings):
    wrapper = BaseAgentWrapper(
        settings={"job_tools": ["version", "version"], "base_system_prompt": "", **settings},
    )
    wrapper.app = app
    return wrapper


async def test_custom_tool_preserves_identity_and_injected_arguments(tmp_path):
    class Demo(Application):
        def bind_agent_tool(self, tool: BoundTool) -> BoundTool:
            async def handle(call, arguments):
                assert current_caller.get() == tool.caller
                assert arguments.pop("labels").pop() == tool.caller.subject
                assert arguments.pop("source") == "app"
                return await call(**arguments)

            schema = {
                "oneOf": [{"$ref": "#/$defs/item"}],
                "$defs": {"item": {"properties": {"labels": {}, "source": {}}, "required": ["labels", "source"]}},
            }
            return replace(tool, description=tool.caller.subject, parameters=schema, handler=handle)

    async with Demo(workspace={"root": str(tmp_path)}) as app:
        wrapper = wrapper_for(app, injected_job_kwargs={"source": "app"})
        ready = asyncio.Barrier(2)

        async def turn(subject):
            labels = [subject]
            token = current_caller.set(Caller(subject, "ws"))
            try:
                with wrapper._invocation({"injected_job_kwargs": {"labels": labels}}) as options:
                    (tool,) = options["bound_tools"]
                    assert "injected_job_kwargs" not in options
                    assert tool.description == subject
                    assert tool.schema()["$defs"]["item"] == {"properties": {}, "required": []}
                    assert tool.parameters["$defs"]["item"]["required"] == ["labels", "source"]
                    labels.clear()
                    await ready.wait()
                    with pytest.raises(ValueError, match="injected"):
                        await tool.invoke({"source": "model"})
                    with pytest.raises(ValueError, match="Private"):
                        await tool.invoke({"_private": True})
                    # SDK callbacks may arrive in a different context from the original request.
                    callback = Caller("transport")
                    current_caller.set(callback)
                    for _ in range(2):
                        assert (await tool.invoke({})).answer == app.version
                        assert current_caller.get() == callback
            finally:
                current_caller.reset(token)

        await asyncio.gather(turn("first"), turn("second"))


async def test_delayed_handler_cannot_dispatch_after_revocation(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    class Demo(Application):
        def bind_agent_tool(self, tool):
            async def handle(call, arguments):
                started.set()
                await release.wait()
                return await call(**arguments)

            return replace(tool, handler=handle)

    async with Demo(workspace={"root": str(tmp_path)}) as app:
        with wrapper_for(app)._invocation({}) as options:
            (tool,) = options["bound_tools"]
            pending = asyncio.create_task(tool.invoke({}))
            await started.wait()
        release.set()
        with pytest.raises(PermissionError, match="expired"):
            await pending
        assert "version" not in app.job_manager.history.finished


@pytest.mark.parametrize("end", ["reply_end", "failure", "cancel"])
async def test_stream_revokes_grant_before_returning_control(tmp_path, end):
    async with Application(workspace={"root": str(tmp_path)}) as app:
        wrapper = wrapper_for(app)
        bound = asyncio.Future()

        async def produce(inputs, *, bound_tools, **options):
            (tool,) = bound_tools
            bound.set_result(tool)
            if end == "failure":
                raise RuntimeError("provider error")
            if end == "cancel":
                await asyncio.Future()
            outcome = wrapper._reply_result(session_id="s", result="done", raw={})
            yield wrapper._reply_end(outcome, "t")

        wrapper._reply_stream = produce
        async with aclosing(wrapper.reply_stream("hello")) as stream:
            event = asyncio.create_task(anext(stream))
            tool = await bound
            if end == "failure":
                with pytest.raises(RuntimeError, match="provider error"):
                    await event
            elif end == "cancel":
                assert (await tool.invoke({})).success
                event.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await event
            else:
                assert (await event).event == "end"
            with pytest.raises(PermissionError, match="expired"):
                await tool.invoke({})


async def test_nested_caller_cannot_reuse_another_hosts_agent_or_session(tmp_path):
    from reme_app import FlowError
    from reme_app.core.access import bind_caller
    from reme_app.core.agent_sessions import SessionOwner

    async with Application() as source, Application(workspace={"root": str(tmp_path)}) as target:
        wrapper = wrapper_for(target, job_tools=[])
        wrapper.session_path = tmp_path
        caller = Caller("inbound", "http")
        with bind_caller(source, caller):
            with pytest.raises(FlowError, match="switch applications"):
                with wrapper._invocation({}):
                    pytest.fail("Unexpected cross-application invocation")
            with pytest.raises(FlowError, match="switch applications"):
                SessionOwner(wrapper)
            with pytest.raises(FlowError, match="switch applications"):
                await target.component("agent_wrapper")
            with pytest.raises(FlowError, match="switch applications"):
                target.loaded_component("agent_wrapper")
        with bind_caller(target, caller), wrapper._invocation({}) as invocation:
            assert not invocation["bound_tools"]
            owner = SessionOwner(wrapper)
        assert SessionOwner(wrapper).key != owner.key
