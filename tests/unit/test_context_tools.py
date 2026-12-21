"""Exercise the tools bound to an active batch without sending anything to a model."""

import json
from unittest.mock import AsyncMock

import pytest
from jsonschema import Draft202012Validator

from reme.components.agent.agent_wrapper import CcAgentWrapper, CodexAgentWrapper
from reme.core.job_scope import agent_tool_definition

pytestmark = pytest.mark.asyncio
ROOT = "remefs://global/review"
OVERVIEW = f"{ROOT}/OVERVIEW.md"
TOOLS = ["read_inbox", "shell", "python", "apply_patch", "list_notes", "update_frontmatter", "manage_reminder"]


def application(make_app, tools=TOOLS, **kwargs):
    agent = dict(
        backend="base",
        agent_wrapper="default",
        personal_agent_id="remy",
        topic_name="review",
        job_tools=tools,
        skills=["record-skill", "reminder_skill"],
    )
    return make_app(
        "default",
        components={"inbox": {"review": {"backend": "message"}}, "context_agent": {"review": agent}},
        **kwargs,
    )


async def batch(app, review):
    agent = app.context.components["context_agent"]["review"]
    await agent.inbox.put({"title": "test"}, source="test", dedup_key="1")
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
            base = wrapper.prompt.get_prompt("base_instructions")
            assert agent["system_prompt"] == sdk.system_prompt["prompt"] == base
            assert codex._thread_options(options)["base_instructions"] == base
            assert {f"mcp__reme__{name}" for name in TOOLS} <= set(sdk.allowed_tools)
            record = wrapper.prompt.load_skill("record-skill")
            assert record in query
            tools = {tool.name.removeprefix("reme_"): tool for tool in agent["toolkit"].tool_groups[0].tools}
            assert set(tools) == {tool.name for tool in captured} == set(TOOLS)
            for tool in captured:
                assert tool.description == tools[tool.name].description
                assert tool.input_schema == tools[tool.name].input_schema
                Draft202012Validator.check_schema(tool.input_schema)
            assert "reme_shell" not in tools["read_inbox"].description
            assert "reme_view_image" not in tools["read_inbox"].description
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
            await call("read_inbox")
            notice = await call(
                "manage_reminder", action="add", dedup_key="1", message=dict(title="x", content="y", priority="P1")
            )
            await call("manage_reminder", action="mark_read", notice_id=notice["notice_id"], ok=False)
            await call("manage_reminder", action="cancel", notice_id=notice["notice_id"])

        await batch(app, review)
        assert "mark_read" in app.context.jobs["manage_reminder"].parameters["properties"]["action"]["enum"]
        assert "expected_generation" in app.context.jobs["shell"].parameters["properties"]
