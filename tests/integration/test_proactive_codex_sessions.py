"""Native chat, task follow-ups and reminder delivery using an isolated Codex process."""

import asyncio
from contextlib import aclosing
import json

import pytest

from reme import Application
from reme.config import resolve_app_config
from reme.schema import Event
from reme.schema.agent_inbox import NotificationRef
from reme.schema.proactive_trace import InputTrace


@pytest.fixture(name="native_runtime")
def fixture_native_runtime(tmp_path, local_responses):
    """Exercise the application Jobs through an isolated Codex process and loopback model."""
    base_url, requests = local_responses
    preset = resolve_app_config(config="proactive", log_config=False)
    jobs = preset["jobs"]
    components = preset["components"]
    app = Application(
        workspace_dir=str(tmp_path),
        enable_logo=False,
        log_to_file=False,
        log_to_console=False,
        service={"backend": "cli"},
        components={
            "codex_app_server": {
                "default": {
                    "backend": "sdk",
                    "api_key": "local-stub",
                    "base_url": base_url,
                    "codex_home": str(tmp_path / ".codex"),
                    "config_overrides": ['web_search="disabled"'],
                },
            },
            "agent_wrapper": {
                "default": {
                    "backend": "codex",
                    "model": "probe",
                    "cwd": str(tmp_path),
                    "sandbox_network_access": components["agent_wrapper"]["default"]["sandbox_network_access"],
                },
            },
            "agent_runtime": {
                "Remy": {
                    "backend": "chat",
                    "sandbox_network_access": components["agent_runtime"]["Remy"]["sandbox_network_access"],
                },
            },
            "agent_manager": {"default": {"backend": "local", "allowed_job_tools": ["submit_summary"]}},
        },
        jobs={
            name: jobs[name]
            for name in (
                "run_chat_agent",
                "process_chat_notifications",
                "submit_chat_reply",
                "create_chat_session",
                "cancel_agent_turn",
                "run_proactive_agent",
                "ask_agent",
                "manage_proactive_runtime",
                "submit_summary",
                "read_agent_session",
            )
        },
    )
    return app, requests


@pytest.mark.asyncio
async def test_shell_network_policy_follows_runtime_on_the_same_thread(native_runtime):
    """Exercise native thread creation and resume with different policies on the same workspace."""
    app, _ = native_runtime
    async with asyncio.timeout(60), app:
        chat = app.context.components["agent_runtime"]["Remy"]
        chat_network = chat.binding.sandbox_network_access
        for enabled in (chat_network, chat_network, None, chat_network):
            chat.binding.sandbox_network_access = enabled
            result = await app.run_job("run_chat_agent", query="Check current policy")
            assert result.success, result.answer
        session_id = (await chat.current_session()).session_id
        rollout = await chat.agent_wrapper.get_session_path(session_id)
        rows = [json.loads(line) for line in rollout.read_text(encoding="utf-8").splitlines()]
        policies = [row["payload"]["sandbox_policy"] for row in rows if row["type"] == "turn_context"]
        assert [policy["type"] for policy in policies] == ["workspace-write"] * 4
        assert [policy.get("network_access", False) for policy in policies] == [True, True, False, True]


@pytest.mark.asyncio
async def test_chat_configuration_change_reuses_its_native_session(native_runtime):
    """A changed tool binding reaches the model on the next turn of the same conversation."""
    app, requests = native_runtime
    async with asyncio.timeout(60), app:
        chat = app.context.components["agent_runtime"]["Remy"]
        first = await app.run_job("run_chat_agent", query="original chat marker")
        assert first.success, first.answer
        session_id = (await chat.current_session()).session_id
        chat.binding.job_tools = ["submit_summary"]
        chat.binding.effort = "high"
        chat.agent_wrapper.kwargs["model"] = "updated-probe"
        second = await app.run_job("run_chat_agent", query="updated chat marker")
        assert second.success, second.answer
        assert (await chat.current_session()).session_id == session_id
        assert (await chat.sessions.list())["total"] == 1
        assert len(requests) == 2
        assert "submit_summary" not in json.dumps(requests[0]["tools"])
        assert "submit_summary" in json.dumps(requests[1]["tools"])
        assert "original chat marker" in json.dumps(requests[1]["input"])
        assert requests[1]["model"] == "updated-probe"
        assert requests[1]["reasoning"]["effort"] == "high"


@pytest.mark.asyncio
async def test_first_chat_after_rotation_uses_updated_settings(native_runtime):
    """Opening an empty conversation and then configuring tools still permits its first message."""
    app, requests = native_runtime
    async with asyncio.timeout(30), app:
        chat = app.context.components["agent_runtime"]["Remy"]
        created = await app.run_job("create_chat_session")
        assert created.success, created.answer
        session_id = (await chat.current_session()).session_id
        chat.binding.job_tools = ["submit_summary"]
        first = await app.run_job("run_chat_agent", query="first chat after rotation")
        assert first.success, first.answer
        assert (await chat.current_session()).session_id == session_id
        assert len(requests) == 1 and "submit_summary" in json.dumps(requests[0]["tools"])


@pytest.mark.asyncio
async def test_chat_restores_session_with_reconfigured_application(native_runtime):
    """Load the saved chat under new component configuration, then explicitly start a new role."""
    app, requests = native_runtime
    async with asyncio.timeout(60), app:
        first = await app.run_job("run_chat_agent", query="before restart")
        assert first.success, first.answer
        chat = app.context.components["agent_runtime"]["Remy"]
        session_id = (await chat.current_session()).session_id

    config = app.config.model_dump(mode="json")
    config["language"] = "en"
    config["components"]["agent_wrapper"]["default"]["model"] = "reconfigured-model"
    config["components"]["agent_runtime"]["Remy"].update(
        job_tools=["submit_summary"],
        effort="high",
        prompt_dict={"system_prompt_en": "Changed role instructions."},
    )
    restarted = Application(**config)
    async with asyncio.timeout(60), restarted:
        chat = restarted.context.components["agent_runtime"]["Remy"]
        second = await restarted.run_job("run_chat_agent", query="after restart")
        assert second.success, second.answer
        assert (await chat.current_session()).session_id == session_id
        assert requests[1]["model"] == "reconfigured-model" and requests[1]["reasoning"]["effort"] == "high"
        assert "submit_summary" in json.dumps(requests[1]["tools"])
        assert "before restart" in json.dumps(requests[1]["input"])
        rotated = await restarted.run_job("create_chat_session")
        assert rotated.success, rotated.answer
        assert (await chat.current_session()).session_id != session_id
        fresh = await restarted.run_job("run_chat_agent", query="first message for new role")
        assert fresh.success, fresh.answer
        assert len(requests) == 3
        assert "Changed role instructions." in json.dumps(requests[2]["input"])
        assert "before restart" not in json.dumps(requests[2]["input"])


@pytest.mark.asyncio
async def test_readonly_followups_resume_one_native_task_without_its_job_tools(native_runtime):
    """Exercise MCP removal, native history inheritance and the model-facing tool list."""
    app, requests = native_runtime
    async with asyncio.timeout(60), app:
        manager = app.context.components["agent_manager"]["default"]
        await manager.create(
            {"agent_name": "probe", "agent_type": "event", "skills": [], "job_tools": ["submit_summary"]},
        )
        task = await manager.resolve("probe")
        await manager.append_events(
            "probe",
            [
                Event(id="original", source="test", description="automatic marker", event_ts=task.now()),
            ],
        )
        async with asyncio.TaskGroup() as group:
            run = group.create_task(app.run_job("run_proactive_agent", agent_name="probe"))
            while task.active_run is None:
                if run.done():
                    pytest.fail(f"Task ended before accepting its question: {run.result().answer}")
                await asyncio.sleep(0.01)
            run_id = task.active_run["run_id"]
            messages = [
                chunk
                async for chunk in app.run_stream_job(
                    "ask_agent",
                    agent_name="probe",
                    query="first question",
                    run_id=run_id,
                    request_id="first-request",
                )
            ]
        assert run.result().success
        assert messages[-1].done and all(chunk.chunk_type != "error" for chunk in messages)
        second = await app.run_job(
            "manage_proactive_runtime",
            action="query",
            agent_name="probe",
            question="second question",
        )
        assert second.success, second.answer
        view = (await app.run_job("read_agent_session", agent_name="probe")).answer
        run_session = (await task.inbox.snapshot())["receipt"].metadata["session_id"]
        assert view["agent"]["session_id"] == run_session
        assert {msg["session_id"] for msg in view["messages"]} == {run_session}
        assert [msg["content"] for msg in view["messages"] if msg["role"] == "user"][-2:] == [
            "first question",
            "second question",
        ]
        assert (await task.sessions.list())["total"] == 1
        assert len(requests) == 3
        assert "submit_summary" in json.dumps(requests[0]["tools"])
        assert all("submit_summary" not in json.dumps(req["tools"]) for req in requests[1:])
        rollout = await task.agent_wrapper.get_session_path(run_session)
        rows = [json.loads(line) for line in rollout.read_text(encoding="utf-8").splitlines()]
        policies = [row["payload"]["sandbox_policy"]["type"] for row in rows if row["type"] == "turn_context"]
        assert policies == ["workspace-write", "read-only", "read-only"]
        history = json.dumps(requests[-1]["input"])
        assert all(marker in history for marker in ("automatic marker", "first question", "second question"))

    # Recover without the previous application, Codex process or in-memory receipt.
    restarted = Application(**app.config.model_dump(mode="json"))
    async with asyncio.timeout(60), restarted:
        first_turn = next(msg["turn_id"] for msg in view["messages"] if msg["content"] == "first question")
        reconnect = {
            "agent_name": "probe",
            "query": "first question",
            "run_id": run_id,
            "request_id": "first-request",
            "resume": True,
            "resume_turn_id": first_turn,
        }
        recovered = [chunk async for chunk in restarted.run_stream_job("ask_agent", **reconnect)]
        replies = [chunk.chunk for chunk in recovered if chunk.chunk_type == "data"]
        assert recovered[-1].done and [
            (r["session_id"], r["turn_id"], r["content"], r["outcome"]) for r in replies
        ] == [
            (run_session, first_turn, "Done", "completed"),
        ]
        mismatch = [chunk async for chunk in restarted.run_stream_job("ask_agent", **{**reconnect, "query": "other"})]
        assert mismatch[-1].done and any(chunk.chunk_type == "error" for chunk in mismatch)
        assert len(requests) == 3

        manager = restarted.context.components["agent_manager"]["default"]
        task = await manager.resolve("probe")
        await manager.append_events(
            "probe",
            [Event(id="new", source="test", description="new round marker", event_ts=task.now())],
        )
        next_run = await restarted.run_job("run_proactive_agent", agent_name="probe")
        assert next_run.success, next_run.answer
        new_session = (await task.inbox.snapshot())["receipt"].metadata["session_id"]
        assert new_session != run_session
        followup = await restarted.run_job(
            "manage_proactive_runtime",
            action="query",
            agent_name="probe",
            run_id=run_id,
            question="another question about the original run",
        )
        assert followup.success, followup.answer
        assert len(requests) == 5
        assert "first question" not in json.dumps(requests[3]["input"])
        assert "new round marker" not in json.dumps(requests[4]["input"])
        assert "second question" in json.dumps(requests[4]["input"])
        assert (await task.sessions.list())["total"] == 2
        opened = await restarted.run_job("read_agent_session", agent_name="probe")
        pinned = await restarted.run_job("read_agent_session", agent_name="probe", run_id=run_id)
        assert opened.answer["agent"]["session_id"] == new_session
        assert pinned.answer["agent"]["session_id"] == run_session
        assert pinned.answer["latest_task_run_id"] == opened.answer["agent"]["run_id"]
        assert pinned.answer["messages"][-2]["content"] == "another question about the original run"


@pytest.mark.asyncio
async def test_concurrent_readers_and_cancelled_question_wait_for_task_commit(native_runtime, monkeypatch):
    """Duplicate readers share one turn and a cancelled waiter never reaches Codex."""
    app, requests = native_runtime
    async with asyncio.timeout(60), app:
        manager = app.context.components["agent_manager"]["default"]
        await manager.create({"agent_name": "parallel", "agent_type": "event", "skills": []})
        task = await manager.resolve("parallel")
        await manager.append_events(
            "parallel",
            [Event(id="event", source="test", description="original", event_ts=task.now())],
        )
        at_commit, release = asyncio.Event(), asyncio.Event()
        commit = task.commit_round

        async def hold_commit(*args):
            at_commit.set()
            await release.wait()
            return await commit(*args)

        monkeypatch.setattr(task, "commit_round", hold_commit)
        async with asyncio.TaskGroup() as group:
            auto = group.create_task(app.run_job("run_proactive_agent", agent_name="parallel"))
            await at_commit.wait()
            target = {"agent_name": "parallel", "run_id": task.active_run["run_id"]}

            async def collect(stream):
                return [chunk async for chunk in stream]

            # Receiving the request receipt acknowledges queue admission independently of generation.
            async def subscribe(question, **extra):
                stream = app.run_stream_job("ask_agent", **target, query=question, request_id=question, **extra)
                ack = await anext(stream)
                assert ack.chunk == {"request_id": question}
                return stream

            async with aclosing(await subscribe("first")):
                duplicates = [group.create_task(collect(await subscribe("first", resume=True))) for _ in range(4)]
                cancelled = group.create_task(collect(await subscribe("cancelled")))
                second = group.create_task(collect(await subscribe("second")))
                stop = await app.run_job("cancel_agent_turn", agent_name="parallel", request_id="cancelled")
                assert stop.success
                assert [c.chunk["outcome"] for c in await cancelled if c.chunk_type == "data"] == ["interrupted"]
                assert len(requests) == 1 and not await task.inbox.receipts()
                release.set()
        assert auto.result().success

        def terminal(reader):
            chunks = reader.result()
            assert chunks[-1].done
            latest = [c.chunk for c in chunks if c.chunk_type == "data"][-1]
            assert latest["outcome"] == "completed"
            return latest["turn_id"]

        shared = {terminal(reader) for reader in duplicates}
        assert len(shared) == 1 and terminal(second) not in shared
        assert len(requests) == 3
        history = (await app.run_job("read_agent_session", agent_name="parallel")).answer["messages"]
        questions = [m["content"] for m in history if m["role"] == "user"]
        assert len(questions) == 3 and questions[-2:] == ["first", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["skip", "send"])
async def test_native_reminder_fork_only_delivers_its_selected_content(native_runtime, tool_calls, decision):
    """The model calls the real scoped reminder tool and only the final delivery enters Chat."""
    app, requests = native_runtime
    async with asyncio.timeout(60), app:
        manager = app.context.components["agent_manager"]["default"]
        await manager.create({"agent_name": "sender", "agent_type": "event", "notify_windows": []})
        sender = await manager.resolve("sender")
        chat = app.context.components["agent_runtime"]["Remy"]
        chat_reply = await app.run_job("run_chat_agent", query="private chat context")
        assert chat_reply.success, chat_reply.answer
        session_id = (await chat.current_session()).session_id
        reference = NotificationRef(
            id=NotificationRef.message_identity("sender", "source-run"),
            source_agent="sender",
            message="private reminder evidence",
            priority="P2",
            created_at=sender.now(),
            trace=InputTrace(run_id="source-run"),
        )
        delivery = await sender.outbox.prepare_reference(reference)
        await sender.outbox.deliver(delivery.id)
        args = {"action": decision}
        if decision == "send":
            args["content"] = "Published reminder."
        tool_calls[2] = ("submit_chat_reply", args)
        result = await app.run_job("process_chat_notifications", priority="P2", msg_ids=[reference.id])
        assert result.success, result.answer
        assert result.answer == {"sent": decision == "send"}
        assert not await chat.inbox.pending_ids()
        assert len(requests) == 3
        assert "submit_chat_reply" in json.dumps(requests[1]["tools"])
        assert all(
            marker in json.dumps(requests[1]["input"])
            for marker in ("private reminder evidence", "private chat context")
        )
        assert (await chat.current_session()).session_id == session_id
        view = (await app.run_job("read_agent_session", agent_name="Remy")).answer
        assert [m["content"] for m in view["messages"] if m["role"] == "user"] == ["private chat context"]
        notifications = [m["content"] for m in view["messages"] if m["source"] == "proactive"]
        assert notifications == (["Published reminder."] if decision == "send" else [])
        assert "private reminder evidence" not in json.dumps(view["messages"])
