"""Exercise the tools bound to an active batch without sending anything to a model."""

import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from jsonschema import Draft202012Validator

from reme.components.agent.agent_wrapper import CcAgentWrapper, CodexAgentWrapper
from reme.components.connector import Page
from reme.core.job_scope import agent_tool_definition, agent_tools

pytestmark = pytest.mark.asyncio
ROOT = "remefs://global/review"
OVERVIEW = f"{ROOT}/OVERVIEW.md"
TOOLS = ["read_inbox", "shell", "python", "apply_patch", "list_notes", "update_frontmatter", "manage_reminder"]


def application(make_app, tools=TOOLS, **kwargs):
    agent = dict(
        backend="topic",
        agent_wrapper="default",
        personal_agent_id="remy",
        topic_name="review",
        job_tools=tools,
        skills=["record-skill"],
    )
    return make_app(
        "default",
        components={"inbox": {"review": {"backend": "message"}}, "context_agent": {"review": agent}},
        **kwargs,
    )


async def pending_agent(app, cursor=1):
    agent = app.context.components["context_agent"]["review"]
    page = Page(items=[{"title": "test"}], next_cursor={"id": cursor})
    await agent.inbox.collect(SimpleNamespace(name="test", fetch=AsyncMock(return_value=page)))
    return agent


async def batch(app, review, *, cursor=1):
    agent = await pending_agent(app, cursor)
    wrapper = agent.agent_wrapper

    async def reply(query, **kwargs):
        options = await wrapper._session_options(kwargs)

        async def call(name, *, ok=True, **args):
            assert name in options["job_tools"]
            result = await app.run_job(name, **args, **options["injected_job_kwargs"])
            assert result.success is ok, (name, args, result.answer)
            return result.answer

        await review(call, query, options)
        return {"status": "completed"}

    wrapper.reply = reply
    assert await agent.run() == "completed"


async def test_delayed_tool_calls_cannot_open_another_batch(make_app):
    async with application(make_app) as app:
        previous = {}

        async def first(call, query, options):
            previous.update(options["injected_job_kwargs"])
            await call("read_inbox")

        async def second(call, query, options):
            assert not (await app.run_job("read_inbox", **previous)).success
            assert not app.context.components["context_agent"]["review"].active.opened
            await call("read_inbox")

        await batch(app, first)
        assert agent_tools.get() is None
        assert not (await app.run_job("read_inbox", **previous)).success
        await batch(app, second, cursor=2)


@pytest.mark.parametrize("with_patch", [False, True])
async def test_read_tools_never_gain_writes(make_app, with_patch):
    tools = TOOLS if with_patch else [name for name in TOOLS if name != "apply_patch"]
    async with application(make_app, tools) as app:

        async def review(call, query, options):
            await call("shell", cmd="python -c 'print(1)'", ok=False)
            await call("read_inbox")
            assert "topic_name: review" in await call("python", code=f"print(reme.cat('{OVERVIEW}').text)")
            assert "-i" not in await call("shell", cmd="sed --help")
            for cmd in ["tee --help", f"echo bad >> {OVERVIEW}", f"sed -i 's/review/bad/' {OVERVIEW}"]:
                await call("shell", cmd=cmd, ok=False)
            patch = f"*** Begin Patch\n*** Delete File: {OVERVIEW}\n*** End Patch"
            for code in [f"reme.tee('{OVERVIEW}', stdin='bad')", f"reme.apply_patch({patch!r})"]:
                await call("python", code=code, ok=False)
            assert "topic_name: review" in await call("shell", cmd=f"cat {OVERVIEW}")

        await batch(app, review)


@pytest.mark.parametrize("language", ["zh", "en"])
async def test_note_patch_prompt_example(make_app, language):
    async with application(make_app, language=language) as app:

        async def review(call, query, options):
            description, _ = agent_tool_definition(app.context.jobs["apply_patch"], {})
            assert description == app.context.jobs["apply_patch"].description
            assert "OVERVIEW.md" not in description and "update_frontmatter" not in description
            sample = description.split("```text\n")[1].split("\n```")[0]
            patch = sample.replace("remefs://project/mailer", ROOT)
            await call("read_inbox")
            original = "+Mail 42 arrived twice after a timeout.\n+TODO trace message 42"
            await call("apply_patch", patch=f"*** Begin Patch\n*** Add File: {ROOT}/mon.md\n{original}\n*** End Patch")
            await call("update_frontmatter", path=f"{ROOT}/mon.md", key="description", value="keep")
            await call("apply_patch", patch=patch)
            note = await call("shell", cmd=f"cat {ROOT}/mon.md")
            assert "description: keep" in note and note.endswith("DONE trace message 42\n")
            assert "# Retry" in await call("shell", cmd=f"cat {ROOT}/retry.md")
            duplicate = "*** Begin Patch\n" + patch[patch.index("*** Add File:") :]
            await call("apply_patch", patch=duplicate, ok=False)

        await batch(app, review)


async def test_note_lifecycle_and_protected_metadata(make_app):
    async with application(make_app) as app:

        async def review(call, query, options):
            async def patch(edit, ok=True):
                return await call("apply_patch", patch=f"*** Begin Patch\n{edit}\n*** End Patch", ok=ok)

            old, new = f"{ROOT}/old.md", f"{ROOT}/details/new.md"
            add = f"*** Add File: {old}\n+old"
            await patch(add, ok=False)
            await call("read_inbox")
            await patch(add)
            await call("update_frontmatter", path=old, key="description", value="keep")
            await call("update_frontmatter", path=old, key="memory_tags", value=["keep"])
            notes = (await call("list_notes", path=ROOT))["items"]
            assert [note["path"] for note in notes] == [OVERVIEW, old]
            assert notes[1] == {"path": old, "name": "old.md", "description": "keep"}
            await call("list_notes", path="remefs://project", ok=False)
            await call("update_frontmatter", path=OVERVIEW, key="custom", value={"x": [1, True]})
            await call("update_frontmatter", path=OVERVIEW, key="topic_name", value="bad", ok=False)
            await call("update_frontmatter", path=OVERVIEW, key="description", value=2, ok=False)
            await patch(f"*** Update File: {OVERVIEW}\n@@\n+index")
            for edit in [
                add,
                f"*** Add File: {OVERVIEW}\n+overwrite",
                f"*** Delete File: {OVERVIEW}",
                f"*** Update File: {OVERVIEW}\n*** Move to: {new}\n@@\n index",
                f"*** Update File: {old}\n@@\n-old\n+---\n+topic_name: bad\n+---",
                f"*** Add File: {ROOT}/other.txt\n+bad",
                "*** Add File: remefs://global/other.md\n+outside",
            ]:
                await patch(edit, ok=False)
            for destination in [OVERVIEW, f"{ROOT}/OVERVIEW.MD", f"{ROOT}/invalid.txt", "remefs://resource/a.md"]:
                await patch(f"*** Update File: {old}\n*** Move to: {destination}\n@@\n old", ok=False)
            await patch(f"*** Update File: {old}\n*** Move to: {new}\n@@\n-old\n+new")
            await call("shell", cmd=f"cat {old}", ok=False)
            note = await call("shell", cmd=f"cat {new}")
            assert "description: keep" in note and "memory_tags:" in note and note.endswith("new\n")
            await patch(add)
            await patch(f"*** Update File: {old}\n*** Move to: {new}\n@@\n old", ok=False)
            assert note == await call("shell", cmd=f"cat {new}")
            await patch(f"*** Delete File: {old}\n*** Delete File: {new}")
            await call("shell", cmd=f"cat {new}", ok=False)
            overview = await call("shell", cmd=f"cat {OVERVIEW}")
            assert "topic_name: review" in overview and overview.endswith("index\n")

        await batch(app, review)
        external = await app.run_job("update_frontmatter", path=OVERVIEW, key="topic_name", value="bad")
        assert not external.success


@pytest.mark.parametrize("job_tools", [[], ["shell"]])
@pytest.mark.parametrize("language", ["en", "zh"])
async def test_agent_prompt_override_replaces_the_localized_default(make_app, monkeypatch, language, job_tools):
    config = {"base_system_prompt": "Test prompt", "job_tools": job_tools}
    async with make_app("default", language=language, components={"agent_wrapper": {"default": config}}) as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
        wrapper.as_llm.model = AsyncMock(model="test", context_size=200000)
        monkeypatch.setattr(wrapper, "_create_agent", lambda **kwargs: kwargs)
        options = await wrapper._session_options({})
        agent, _ = await wrapper._build_agent("hello", **options)
        claude = CcAgentWrapper(app_context=app.context, **config)._build_options("hello", **options)
        codex = CodexAgentWrapper(app_context=app.context, **config)._thread_options(options)
        assert agent["system_prompt"] == claude.system_prompt["prompt"] == "Test prompt"
        assert codex["base_instructions"] == agent["system_prompt"]
        assert "developer_instructions" not in codex


@pytest.mark.parametrize("language", ["en", "zh"])
async def test_sdk_descriptions_and_sender_schema_are_batch_local(make_app, monkeypatch, language):
    async with application(make_app, language=language) as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
        claude = CcAgentWrapper(app_context=app.context)
        codex = CodexAgentWrapper(app_context=app.context)
        wrapper.as_llm.model = AsyncMock(model="test", context_size=200000)
        monkeypatch.setattr(wrapper, "_create_agent", lambda **kwargs: kwargs)
        captured = []
        monkeypatch.setattr("claude_agent_sdk.create_sdk_mcp_server", lambda **kw: captured.extend(kw["tools"]) or {})

        async def review(call, query, options):
            agent, _ = await wrapper._build_agent(query, **options)
            sdk = claude._build_options(query, **options)
            base = wrapper.prompt.get_prompt("base_system_prompt")
            record = wrapper.prompt.load_skill("record-skill")
            expected = f"{base}\n\n{record}"
            assert agent["system_prompt"] == sdk.system_prompt["prompt"] == expected
            assert codex._thread_options(options)["base_instructions"] == expected
            assert {f"mcp__reme__{name}" for name in TOOLS} <= set(sdk.allowed_tools)
            assert record not in query and OVERVIEW in query
            assert OVERVIEW not in expected
            tools = {tool.name.removeprefix("reme_"): tool for tool in agent["toolkit"].tool_groups[0].tools}
            assert set(tools) == {tool.name for tool in captured} == set(TOOLS)
            for tool in captured:
                assert tool.description == tools[tool.name].description
                assert tool.input_schema == tools[tool.name].input_schema
                Draft202012Validator.check_schema(tool.input_schema)
            inbox = tools["read_inbox"].description
            assert "published_at" in inbox and "reme_shell" not in inbox and "reme_view_image" not in inbox
            assert "omitted_chars" not in query and "published_at" not in query
            assert "expected_generation" not in tools["shell"].input_schema["properties"]
            for name in ["shell", "python"]:
                assert ("只读" if language == "zh" else "read-only") in tools[name].description.lower()
            assert all(ROOT not in tool.description for tool in tools.values())
            assert "reme.tee" not in tools["python"].description
            assert tools["apply_patch"].description == app.context.jobs["apply_patch"].description
            assert all(term in record for term in ("OVERVIEW.md", "reme_list_notes", "reme_update_frontmatter"))
            keys = tools["update_frontmatter"].input_schema["properties"]["key"]
            assert keys["type"] == "string" and "enum" not in keys
            schema = tools["manage_reminder"].input_schema
            assert "mark_read" not in json.dumps(schema)
            validator = Draft202012Validator(schema)
            assert validator.is_valid({"action": "list", "status": "read"})
            assert not validator.is_valid({"action": "cancel"})
            assert set(schema["properties"]) == {
                "action",
                "status",
                "notice_id",
                "include_read_hours",
                "priority",
                "content",
            }
            add = {"action": "add", "priority": "P1", "content": "Release failed"}
            assert validator.is_valid(add)
            assert validator.is_valid({"include_read_hours": 24})
            for invalid in (
                {"action": "add", "priority": "P1"},
                {"action": "add", "content": "x"},
                {"content": "x"},
                {"priority": "P1"},
                {**add, "content": " "},
                {**add, "status": "read"},
                {**add, "notice_id": "NOTICE_ID"},
                {**add, "include_read_hours": 1},
                {"action": "cancel", "notice_id": "NOTICE_ID", "status": "pending"},
                {"include_read_hours": 0},
                {"include_read_hours": 25},
                {"include_read_hours": True},
                {"include_read_hours": 1, "status": "all"},
                {"include_read_hours": 1, "notice_id": "NOTICE_ID"},
            ):
                assert not validator.is_valid(invalid), invalid
            await call("read_inbox")
            notice = await call("manage_reminder", **add)
            key = notice["notice_id"]
            await call("manage_reminder", action="mark_read", notice_id=key, ok=False)
            assert await call("manage_reminder") == [notice]
            assert await call("manage_reminder", include_read_hours=24) == [notice]
            cancelled = await call("manage_reminder", action="cancel", notice_id=key)
            assert cancelled["status"] == "cancelled"
            assert await call("manage_reminder") == []
            assert await call("manage_reminder", include_read_hours=24) == []
            assert await call("manage_reminder", status="all") == [cancelled]
            assert await call("manage_reminder", notice_id=key) == [cancelled]
            assert await call("manage_reminder", **add) == cancelled

        await batch(app, review)
        assert wrapper.system_prompt == wrapper.prompt.get_prompt("base_system_prompt")
        assert "mark_read" in app.context.jobs["manage_reminder"].parameters["properties"]["action"]["enum"]
        assert "expected_generation" in app.context.jobs["shell"].parameters["properties"]


async def test_skills_are_local_to_each_concurrent_batch(make_app):
    async with application(make_app) as app:
        agents = app.context.components["context_agent"]
        wrapper = app.context.components["agent_wrapper"]["default"]
        first, second = agents["review"], agents["auto-project"]
        assert first.agent_wrapper is second.agent_wrapper is wrapper
        assert first.skills != second.skills

        async def render(agent):
            token = agent_tools.set(agent)
            try:
                await asyncio.sleep(0)
                return wrapper.system_prompt
            finally:
                agent_tools.reset(token)

        prompts = await asyncio.gather(render(first), render(second))
        assert prompts == ["\n\n".join((wrapper.base_system_prompt, *agent.skills)) for agent in (first, second)]
        assert wrapper.system_prompt == wrapper.base_system_prompt


@pytest.mark.parametrize("language", ["zh-CN", "en", "fr"])
async def test_each_agent_loads_its_own_complete_task(make_app, language):
    async with application(make_app, language=language) as app:
        agents = app.context.components["context_agent"]
        for name, backend, english, chinese in (
            ("auto_memory", "memory", "Session handoff", "会话交接"),
            ("auto-dream", "dream", "Long-term preferences", "长期偏好"),
            ("auto-project", "project", "Project conventions", "项目约定"),
            ("review", "topic", "topic overview", "主题记忆"),
        ):
            agent = agents[name]
            assert agent.backend == backend
            assert type(agent).__module__.endswith("." + backend)
            task = agent.prompt.get_prompt("task")
            assert (chinese if language == "zh-CN" else english) in task
            assert "{path}" in task and "reme_read_inbox()" in task


async def test_task_override_is_the_entire_query_and_renders_only_known_variables(make_app):
    template = '[sample] {"json": true} {unknown} {path.name} {path} {path} {current_time}'
    args = {"agent_name": "review"}
    async with application(make_app, timezone="Asia/Kathmandu") as app:
        initial = (await app.run_job("manage_agent", action="get_task", **args)).answer
        assert initial["source"] == "default" and "{path}" in initial["task"]
        result = await app.run_job("manage_agent", action="update_task", task=template, **args)
        assert result.success and result.answer["task"] == template

    async with application(make_app, timezone="Asia/Kathmandu") as app:
        saved = (await app.run_job("manage_agent", action="get_task", **args)).answer
        assert saved["source"] == "workspace" and saved["task"] == template

        async def review(call, query, options):
            content, timestamp = query.rsplit(" ", 1)
            assert content == template.removesuffix(" {current_time}").replace("{path}", OVERVIEW)
            assert datetime.fromisoformat(timestamp).utcoffset() == timedelta(hours=5, minutes=45)
            await call("read_inbox")

        await batch(app, review)
        assert (await app.run_job("manage_agent", action="reset_task", **args)).answer == initial


async def test_retries_share_one_budget_but_never_share_read_access(make_app):
    async with application(make_app) as app:
        agent = app.context.components["context_agent"]["review"]
        await agent.manage_task("update_task", task="Review {path}")
        attempts = []

        async def review(call, query, options):
            args = options["injected_job_kwargs"]
            assert not agent.active.opened
            if attempts:
                assert not (await app.run_job("read_inbox", **attempts[-1])).success
            attempts.append(args)
            if len(attempts) == 1:
                await call("read_inbox")
                raise TimeoutError("provider timeout")
            if len(attempts) == 2:
                assert query == f"Review {OVERVIEW}"
                await agent.active.read()
                await call("manage_reminder", action="add", priority="P1", content="premature", ok=False)
                return
            assert len(attempts) == 3 and "reme_read_inbox()" in query
            assert (await call("read_inbox"))["items"] == [{"title": "test"}]

        await batch(app, review)
        assert len(attempts) == 3
        assert not await agent.inbox.has_pending()
        assert agent_tools.get() is None


@pytest.mark.parametrize("status", ["waiting", "interrupted", "failed"])
async def test_only_failures_retry_and_keep_the_batch(make_app, status):
    async with application(make_app) as app:
        agent = await pending_agent(app)
        agent.agent_wrapper.reply = AsyncMock(return_value={"status": status})
        assert await agent.run() == status
        assert agent.agent_wrapper.reply.await_count == (3 if status == "failed" else 1)
        assert await agent.inbox.has_pending()


@pytest.mark.parametrize("error", [PermissionError, asyncio.CancelledError])
async def test_denial_and_cancellation_stop_retries(make_app, error):
    async with application(make_app) as app:
        agent = await pending_agent(app)
        agent.agent_wrapper.reply = AsyncMock(side_effect=error)
        with pytest.raises(error):
            await agent.run()
        agent.agent_wrapper.reply.assert_awaited_once()
        assert await agent.inbox.has_pending()
        assert agent.active is agent.inbox.control.running is None


async def test_ack_failure_retries_only_the_ack(make_app, monkeypatch):
    async with application(make_app) as app:
        agent = app.context.components["context_agent"]["review"]
        ack = agent.inbox.ack
        calls = 0

        async def flaky_ack(refs):
            nonlocal calls
            calls += 1
            if calls < 3:
                raise OSError("temporary write failure")
            await ack(refs)

        monkeypatch.setattr(agent.inbox, "ack", flaky_ack)

        async def read(call, query, options):
            assert calls == 0
            await call("read_inbox")

        await batch(app, read)
        assert calls == 3 and not await agent.inbox.has_pending()


async def test_mixed_failures_do_not_restart_the_retry_budget(make_app):
    async with application(make_app) as app:
        agent = await pending_agent(app)
        agent.agent_wrapper.reply = AsyncMock(
            side_effect=[{"status": "failed"}, {"status": "completed"}, TimeoutError("last attempt")]
        )
        with pytest.raises(TimeoutError, match="last attempt"):
            await agent.run()
        assert agent.agent_wrapper.reply.await_count == 3
        assert await agent.inbox.has_pending()
        assert agent.active is agent.inbox.control.running is agent_tools.get() is None
