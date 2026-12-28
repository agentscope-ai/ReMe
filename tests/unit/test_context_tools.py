"""Exercise the tools bound to an active batch without sending anything to a model."""

import asyncio
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from jsonschema import Draft202012Validator
from native_cases import bind_component, invoke, storage_components

from reme.core.prompt import PromptHandler
from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.schema.message import Page
from reme.plugins.context_agent.components.agent.base import ContextAgent
from reme.plugins.context_agent.components.agent_wrapper import (
    CcAgentWrapper,
    CodexAgentWrapper,
)
from reme.plugins.context_agent.runtime.tools import agent_tools, configured_job_arguments, invoke_tool
from reme.plugins.file_system.documents.markdown import editable_frontmatter

pytestmark = pytest.mark.usefixtures("review_plugin")
ROOT = "remefs://plugin/review"
SUMMARY = f"{ROOT}/SUMMARY.md"
TOOLS = ["read_inbox", "shell", "python", "apply_patch", "list_frontmatter", "update_frontmatter", "reminder_outbox"]
RECORD = "remefs://skills/builtin/reme-record/SKILL.md"
CUSTOM = "remefs://skills/custom/review/SKILL.md"


def application(make_app, tools=TOOLS, *, preset="default", skills=("reme-record",), storage="local", **kwargs):
    agent = dict(
        backend="review",
        agent_wrapper="default",
        personal_agent_id="remy",
        job_tools=tools,
        skills=list(skills),
    )
    return make_app(
        preset,
        plugins=["test-review"],
        components={
            "inbox": {"review": {"backend": "message", "min_items": 1}},
            "context_agent": {"review": agent},
            **storage_components(storage),
        },
        **kwargs,
    )


async def pending_agent(app, cursor=1):
    agent = await app.component("context_agent", "review")
    page = Page(items=[{"title": "test"}], next_cursor={"id": cursor})
    await agent.inbox.collect(SimpleNamespace(name="test", fetch=AsyncMock(return_value=page)))
    return agent


async def batch(app, review, *, cursor=1):
    agent = await pending_agent(app, cursor)
    wrapper = agent.agent_wrapper

    async def reply(query, **kwargs):
        options = wrapper._session_options(kwargs)

        async def call(name, *, ok=True, **args):
            result = await invoke_tool(
                app.job_manager.jobs[name], args, options["injected_job_kwargs"], options["job_tools"]
            )
            assert result.success is ok, (name, args, result.answer)
            return result.answer if result.success else result.metadata["error"]["message"]

        try:
            await review(call, query, options)
        except AssertionError as exc:
            # Keep test failures out of the agent's retry loop.
            pytest.fail(str(exc))
        return {"status": "completed"}

    wrapper.reply = reply
    assert await agent.run() == "completed"


async def test_plugin_and_regular_inboxes_are_independent(make_app, storage):
    components = {
        "inbox": {"review": {"backend": "message", "min_items": 1}},
        **storage_components(storage),
    }
    async with make_app("default", components=components) as app:
        inbox = await app.component("inbox", "review")
        assert str(inbox.root) == "remefs://agents/review"
        await inbox.control.switch(False)

    root = RemePath.parse("remefs://agents/plugin/review")
    async with application(make_app, storage=storage) as app:
        agent = await pending_agent(app)
        assert agent.inbox.control.enabled
        assert agent.inbox.root == root
        assert agent.inbox.control.path == root.child("agent.json")
        assert agent.inbox.state_path == root.child("inbox.json")
        assert agent.task_path() == root.child("TASK.md")
        await agent.manage_task("update_task", task="Review pending events.")
        assert not (await invoke(app, "shell", cmd=f"cat {root}/TASK.md")).success
        assert str((await app.component("inbox", "auto-project")).root) == "remefs://agents/auto-project"
        assert str((await app.component("inbox", "remy")).root) == "remefs://agents/remy"

    async with make_app("default", components=components) as app:
        inbox = await app.component("inbox", "review")
        assert not inbox.control.enabled
        assert not await inbox.has_pending()

    async with application(make_app, storage=storage) as app:
        agent = await app.component("context_agent", "review")
        assert agent.inbox.control.enabled
        assert await agent.inbox.has_pending()
        assert await agent.manage_task("get_task") == {"source": "workspace", "task": "Review pending events."}


async def test_prepare_creates_empty_summary_once(make_app, storage):
    async with application(make_app, storage=storage) as app:
        assert await (await app.component("context_agent", "review")).run() == "skipped"
        assert not (await invoke(app, "shell", cmd=f"cat {SUMMARY}")).success

        async def review(call, query, options):
            await call("read_inbox")
            assert (await call("list_frontmatter", path=ROOT))["items"] == [
                {"filename": "SUMMARY.md", "path": SUMMARY, "frontmatter": {}}
            ]
            patch = f"*** Begin Patch\n*** Add File: {SUMMARY}/note.md\n+bad\n*** End Patch"
            await call("apply_patch", patch=patch, ok=False)

        async def summaries():
            assert (await invoke(app, "reconcile_indexes")).success
            result = await invoke(app, "list_context", type="plugin", agent_name="review")
            assert result.success, result.answer
            return result.answer["plugin"]["items"]

        await batch(app, review)
        info = await invoke(app, "shell", cmd=f"stat -c %s {SUMMARY}")
        assert info.success and info.answer.strip() == "0"
        assert await summaries() == []

        async def record(call, query, options):
            await call("read_inbox")
            patch = f"*** Begin Patch\n*** Update File: {SUMMARY}\n@@\n+Reuse the request ID.\n*** End Patch"
            await call("apply_patch", patch=patch)

        await batch(app, record, cursor=2)

        async def reread(call, query, options):
            await call("read_inbox")
            assert await call("shell", cmd=f"cat {SUMMARY}") == "Reuse the request ID.\n"

        await batch(app, reread, cursor=3)
        assert await summaries() == [{"agent_name": "review", "path": ROOT, "summary": "Reuse the request ID."}]


async def test_summary_directory_conflict_keeps_batch_pending(make_app, storage):
    async with application(make_app, storage=storage) as app:
        assert (await invoke(app, "shell", cmd=f"mkdir -p {SUMMARY}")).success
        agent = await pending_agent(app)
        with pytest.raises(FileSystemError, match="Expected a summary file"):
            await agent.run()
        assert await agent.inbox.has_pending()


async def test_batch_file_writes_and_managed_summary(make_app, storage):
    async with application(make_app, storage=storage) as app:

        async def review(call, query, options):
            note = f"{ROOT}/retry.md"
            await call("shell", cmd=f"echo early > {note}", ok=False)
            denied = await call("python", code=f"reme.touch('{note}')", ok=False)
            assert "Exit code 2" in denied
            await call("read_inbox")
            assert not (await call("shell", cmd=f"cat {SUMMARY}")).strip()
            await call("shell", cmd=f"mkdir -p {ROOT}")
            await call("python", code=f"reme.mkdir('-p', '{ROOT}')")
            await call("shell", cmd=f"echo first > {note}")
            await call("python", code=f"reme.tee('-a', '{note}', stdin='second')")
            assert await call("shell", cmd=f"cat {note}") == "first\nsecond"
            script = f"print(reme.stat('-c', '%s', '{note}'), end='')"
            assert (await call("shell", cmd=f'python -c "{script}"')).strip() == "12"

            for cmd in [
                f"echo bad > {SUMMARY}",
                f"sed -i 's/review/bad/' {SUMMARY}",
                f"mv {note} {SUMMARY}",
                f"rm -r {ROOT}",
                "echo bad > remefs://global/other.md",
            ]:
                await call("shell", cmd=cmd, ok=False)
            for code in [
                f"reme.tee('{SUMMARY}', stdin=b'bad')",
                f"reme.rm('{SUMMARY}')",
                f"reme.mv('{SUMMARY}', '{ROOT}/moved.md')",
                "reme.touch('remefs://global/other.md')",
            ]:
                denied = await call("python", code=code, ok=False)
                assert "Exit code 2" in denied
            patch = f"*** Begin Patch\n*** Update File: {SUMMARY}\n@@\n+verified\n*** End Patch"
            await call("apply_patch", patch=patch)
            content = await call("shell", cmd=f"cat {SUMMARY}")
            assert content == "verified\n"
            await call("shell", cmd=f"rm {note}")

        await batch(app, review)


async def test_shell_only_agent_can_use_wasi_within_its_task(make_app):
    async with application(make_app, tools=["read_inbox", "shell"]) as app:

        async def review(call, query, options):
            await call("read_inbox")
            await call("shell", cmd=f"echo written > {ROOT}/note.md")
            for name in ("python", "python3"):
                script = f"print(reme.cat('{ROOT}/note.md'), end='')"
                assert await call("shell", cmd=f'{name} -c "{script}"') == "written\n"
                denied = "reme.cat('remefs://global/other.md')"
                assert "not authorized" in await call("shell", cmd=f'{name} -c "{denied}"', ok=False)

        await batch(app, review)


@pytest.mark.parametrize("language", ["zh", "en"])
async def test_record_and_file_skill_examples_work_together(make_app, language):
    def examples(text, kind):
        return re.findall(rf"```{kind}\n(.*?)\n```", text.replace("\r\n", "\n"), re.S)

    async with application(
        make_app, tools=[*TOOLS, "traverse"], language=language, skills=("reme-record", "reme-fs-mcp")
    ) as app:

        async def review(call, query, options):
            await call("read_inbox")
            record = await call("shell", cmd=f"cat {RECORD}")
            guide = await call("shell", cmd="cat remefs://skills/builtin/reme-fs-mcp/SKILL.md")
            summary, topic = examples(record, "markdown")
            fields, body = editable_frontmatter(topic)
            assert "resource_path=" not in summary and "resource_path=" in body
            sources = re.findall(r"`(resource_path=.*?)`", body)
            assert len(sources) == len(set(sources)) == 2
            assert set(fields) == {"description", "memory_tags"}

            guide = guide.replace("remefs://project/mailer", ROOT)
            create, update, remove = examples(guide, "text")
            links, *edits = [json.loads(block) for block in examples(guide, "json")]
            path = edits[0]["path"]
            filename = path.rsplit("/", 1)[-1]
            assert f"[[./{filename}|" in summary
            await call("apply_patch", patch=create)
            assert (await call("shell", cmd=f"cat {SUMMARY}")).strip() == summary
            assert (await call("shell", cmd=f"cat {path}")).strip().splitlines() == body.strip().splitlines()
            for key, value in fields.items():
                await call("update_frontmatter", path=path, key=key, value=value)

            todo = links["path"]
            assert links["direction"] == "backward" and f"*** Delete File: {todo}" in remove
            pending = f"[[./{todo.rsplit('/', 1)[-1]}]]"
            await call("apply_patch", patch=f"*** Begin Patch\n*** Add File: {todo}\n+Check restart\n*** End Patch")
            await call(
                "apply_patch",
                patch=f"*** Begin Patch\n*** Update File: {SUMMARY}\n@@\n {summary}\n+{pending}\n*** End Patch",
            )
            assert (await invoke(app, "reconcile_indexes")).success
            assert f"{SUMMARY} -> {RemePath.parse(todo)}" in await call("traverse", **links)

            await call("apply_patch", patch=update)
            for edit in edits:
                await call("update_frontmatter", **edit)
            await call(
                "apply_patch", patch=f"*** Begin Patch\n*** Update File: {SUMMARY}\n@@\n-{pending}\n*** End Patch"
            )
            current = (await call("shell", cmd=f"cat {SUMMARY}")).strip()
            saved, revised = editable_frontmatter(await call("shell", cmd=f"cat {path}"))
            assert summary not in current and pending not in current and f"[[./{filename}|" in current
            assert "resource_path=" not in current
            assert saved == {edit["key"]: edit["value"] for edit in edits}
            assert saved["description"] != fields["description"] and isinstance(saved["memory_tags"], list)
            untested = "重启后还没测" if language == "zh" else "Restarts remain untested"
            unknown_cause = "线上原因未确认" if language == "zh" else "production cause unresolved"
            assert untested in body
            for text in (current, saved["description"], revised):
                assert untested not in text
            assert unknown_cause in body and unknown_cause in revised
            assert all(revised.count(source) == 1 for source in sources)
            assert revised.count("turn_id=t8 ") == 1
            assert (await invoke(app, "reconcile_indexes")).success
            assert f"{SUMMARY} -> {RemePath.parse(todo)}" not in await call("traverse", **links)

            await call("apply_patch", patch=remove)
            remaining = (await call("list_frontmatter", path=ROOT))["items"]
            assert {item["filename"] for item in remaining} == {"SUMMARY.md", filename}
            assert editable_frontmatter(await call("shell", cmd=f"cat {path}")) == (saved, revised)

        await batch(app, review)


def test_configured_tool_grants_require_uri_lists():
    for paths in ([], [ROOT, SUMMARY]):
        options = {"_allowed_paths": paths}
        assert configured_job_arguments(options) == options
    for invalid in (ROOT, ["/tmp/note.md"], ["project/team"], {ROOT}):
        with pytest.raises(ValueError):
            configured_job_arguments({"_allowed_paths": invalid})
    with pytest.raises(ValueError, match="Invalid injected"):
        configured_job_arguments({"_agent_tool": True})


async def test_agent_tool_decodes_only_indexed_tag_arrays_once(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        path = "remefs://project/Orchid/stats.md"
        patch = f"*** Begin Patch\n*** Add File: {path}\n+ok\n*** End Patch"
        assert (await app.call("apply_patch", patch=patch)).success
        job = app.job_manager.jobs["update_frontmatter"]

        async def update(value, key="memory_tags"):
            return await invoke_tool(job, {"path": path, "key": key, "value": value}, {}, {job.name})

        encoded = '["统计", "审计"]'
        saved = await update(encoded)
        assert saved.success and saved.answer["changed"]
        assert not (await update(["统计", "审计"])).answer["changed"]
        assert (await update(encoded, "description")).success
        for bad in (json.dumps(encoded), '["统计", false]', '["统计"] extra'):
            rejected = await update(bad)
            assert not rejected.success and rejected.metadata["error"]["code"] == "invalid_tags"

        direct = await app.call("update_frontmatter", path=path, key="memory_tags", value=encoded)
        assert not direct.success and direct.metadata["error"]["code"] == "invalid_tags"
        fields = (await app.call("list_frontmatter", path=path)).answer["items"][0]["frontmatter"]
        assert fields == {"memory_tags": ["统计", "审计"], "description": encoded}


async def test_agent_traverse_validates_decoded_paths_before_reading(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        root = "remefs://project/Orchid"
        paths = [f"{root}/rules.md", f"{root}/audit.md"]
        job = app.job_manager.jobs["traverse"]

        async def traverse(value):
            return await invoke_tool(job, {"path": value}, {"_allowed_paths": [root]}, {job.name})

        direct = await app.call("traverse", path=paths)
        assert direct.success
        encoded = json.dumps(paths)
        result = await traverse(encoded)
        assert result.success and result.metadata["graph"] == direct.metadata["graph"]
        assert (await traverse(paths[0])).metadata["graph"]["seeds"] == paths[:1]
        repeated = await traverse(json.dumps([paths[0]] * 1001))
        assert repeated.metadata["graph"]["seeds"] == paths[:1]
        oversized = await traverse(json.dumps([f"{root}/{i}.md" for i in range(1001)]))
        assert not oversized.success and oversized.metadata["error"]["code"] == "invalid_request"
        assert not (await app.call("traverse", path=encoded)).success
        for bad in ("[]", json.dumps(encoded), encoded + " trailing", json.dumps([paths[0], "/tmp/a.md"])):
            rejected = await traverse(bad)
            assert not rejected.success and rejected.metadata["error"]["code"] == "invalid_request"
        denied = await traverse(json.dumps([paths[0], "remefs://project/Other/a.md"]))
        assert not denied.success and denied.metadata["error"]["code"] == "forbidden"
        assert "graph" not in denied.metadata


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
            too_many = json.dumps([f"tag-{i}" for i in range(21)])
            for bad in ("keep", '["keep",false]', '["keep"] tail', json.dumps('["keep"]'), too_many):
                error = await call("update_frontmatter", path=old, key="memory_tags", value=bad, ok=False)
                assert "memory_tags" in error
            decoded = await call("update_frontmatter", path=old, key="memory_tags", value='["keep","KEEP"]')
            assert decoded == {"path": old, "changed": True}
            direct = await call("update_frontmatter", path=old, key="memory_tags", value=["keep"])
            assert not direct["changed"] and "decoded_tags" not in direct
            notes = (await call("list_frontmatter", path=ROOT))["items"]
            assert [note["path"] for note in notes] == [SUMMARY, old]
            assert notes[1] == {
                "filename": "old.md",
                "path": old,
                "frontmatter": {"description": "keep", "memory_tags": ["keep"]},
            }
            assert (await call("list_frontmatter", path=old))["items"] == [notes[1]]
            await call("list_frontmatter", path="remefs://project", ok=False)
            await call("list_frontmatter", path="remefs://project/other.md", ok=False)
            await call("update_frontmatter", path=SUMMARY, key="custom", value={"x": [1, True]}, ok=False)
            await call("update_frontmatter", path=SUMMARY, key="title", value="bad", ok=False)
            await call("update_frontmatter", path=SUMMARY, key="description", value=2, ok=False)
            await patch(f"*** Update File: {SUMMARY}\n@@\n+index")
            for edit in [
                add,
                f"*** Add File: {SUMMARY}\n+overwrite",
                f"*** Delete File: {SUMMARY}",
                f"*** Update File: {SUMMARY}\n@@\n-index\n+---\n+description: invalid\n+---",
                f"*** Update File: {SUMMARY}\n*** Move to: {new}\n@@\n index",
                f"*** Update File: {old}\n@@\n-old\n+---\n+title: bad\n+---",
                f"*** Add File: {ROOT}/other.txt\n+bad",
                "*** Add File: remefs://global/other.md\n+outside",
            ]:
                await patch(edit, ok=False)
            for destination in [SUMMARY, f"{ROOT}/SUMMARY.MD", f"{ROOT}/invalid.txt", "remefs://resource/a.md"]:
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
            summary = await call("shell", cmd=f"cat {SUMMARY}")
            assert summary == "index\n"

        await batch(app, review)
        external = await invoke(app, "update_frontmatter", path=SUMMARY, key="title", value="bad")
        assert not external.success


@pytest.mark.parametrize("job_tools", [[], ["shell"]])
@pytest.mark.parametrize("language", ["en", "zh"])
async def test_agent_prompt_override_replaces_the_localized_default(make_app, monkeypatch, language, job_tools):
    config = {"base_system_prompt": "Test prompt", "job_tools": job_tools}
    async with make_app("default_as", language=language, components={"agent_wrapper": {"default": config}}) as app:
        wrapper = await app.component("agent_wrapper")
        wrapper.as_llm.model = AsyncMock(model="test", context_size=200000)
        monkeypatch.setattr(wrapper, "_create_agent", lambda **kwargs: kwargs)
        options = wrapper._session_options({})
        agent, _ = await wrapper._build_agent("hello", **options)
        claude = bind_component(app, CcAgentWrapper(**config))._build_options(**options)
        codex = bind_component(app, CodexAgentWrapper(**config))._thread_options(options)
        assert agent["system_prompt"] == claude.system_prompt["prompt"] == "Test prompt"
        assert agent["injection_config"].inject_runtime_state
        assert "CLAUDE_CODE_SIMPLE" not in claude.env
        assert "project_doc_max_bytes" not in codex["config"]
        assert codex["base_instructions"] == agent["system_prompt"]
        assert "developer_instructions" not in codex


@pytest.mark.parametrize("language", ["en", "zh"])
async def test_sdk_descriptions_and_sender_schema_are_batch_local(make_app, monkeypatch, language):
    async with application(make_app, preset="default_as", language=language) as app:
        wrapper = await app.component("agent_wrapper")
        monkeypatch.setattr(wrapper, "native_tools", True)
        claude = bind_component(
            app,
            CcAgentWrapper(
                native_tools=True,
                tools=["Bash"],
                allowed_tools=["Bash"],
                extra_args={"tools": "Bash"},
                mcp_servers={"external": {"command": "unused"}},
            ),
        )
        codex = bind_component(app, CodexAgentWrapper(native_tools=True))
        wrapper.as_llm.model = AsyncMock(model="test", context_size=200000)
        monkeypatch.setattr(wrapper, "_create_agent", lambda **kwargs: kwargs)
        captured = []
        monkeypatch.setattr("claude_agent_sdk.create_sdk_mcp_server", lambda **kw: captured.extend(kw["tools"]) or {})

        async def review(call, query, options):
            injected = {"injected_job_kwargs": options["injected_job_kwargs"]}
            claude_options = claude._session_options(injected)
            codex_options = codex._session_options(injected)
            for config in (options, claude_options, codex_options):
                assert config["native_tools"] is False and config["job_tools"] == TOOLS
            agent, _ = await wrapper._build_agent(query, **options)
            sdk = claude._build_options(**claude_options)
            base = PromptHandler.for_class(ContextAgent, language).get_prompt("system_prompt")
            assert "`read_inbox`" in base and "`read_inbox`" not in query
            assert wrapper.base_system_prompt not in base
            record = wrapper.prompt.load_skill("reme-record").decode()
            fields, body = editable_frontmatter(record)
            intro = wrapper.prompt.get_prompt("skill_instructions")
            assert intro.startswith("## 可用的 ReMe 技能" if language == "zh" else "## Available ReMe skills")
            assert "ReMe Shell" in intro and "cat <path>" in intro
            assert "reme_shell" not in intro and "mcp__reme__shell" not in intro
            expected = (
                f"{base}\n\n{intro}\n\n- name: reme-record\n  description: {fields['description']}\n  path: {RECORD}"
            )
            assert agent["system_prompt"] == sdk.system_prompt["prompt"] == expected
            assert codex._thread_options(codex_options)["base_instructions"] == expected
            assert codex._thread_options(codex_options)["ephemeral"] is True
            assert sdk.tools == sdk.skills == sdk.plugins == []
            assert sdk.extra_args == {"no-session-persistence": None} and sdk.session_store is None
            assert sdk.strict_mcp_config and set(sdk.mcp_servers) == {"reme"}
            assert not agent["injection_config"].inject_runtime_state
            assert sdk.env["CLAUDE_CODE_SIMPLE"] == "1"
            assert sdk.verbatim_prompts and sdk.setting_sources == [] and not sdk.add_dirs and not sdk.hooks
            assert sdk.env["ENABLE_TOOL_SEARCH"] == "false"
            assert {f"mcp__reme__{name}" for name in TOOLS} == set(sdk.allowed_tools)
            assert body.strip() not in query and ROOT in query
            assert body.strip() not in expected and ROOT not in expected
            assert record.strip() in await call("shell", cmd=f"cat {RECORD}")
            tools = {tool.name.removeprefix("reme_"): tool for tool in agent["toolkit"].tool_groups[0].tools}
            assert set(tools) == {tool.name for tool in captured} == set(TOOLS)
            assert "ReMe Shell" in tools["shell"].description
            for tool in captured:
                assert tool.description == tools[tool.name].description
                assert tool.input_schema == tools[tool.name].input_schema
                Draft202012Validator.check_schema(tool.input_schema)
            inbox = tools["read_inbox"].description
            assert "published_at" in inbox and "reme_shell" not in inbox and "reme_view_image" not in inbox
            assert "omitted_chars" not in inbox and "turn_id" not in inbox
            assert "omitted_chars" not in query and "published_at" not in query
            assert "expected_generation" not in tools["shell"].input_schema["properties"]
            assert "set -C" in tools["shell"].description
            assert all(ROOT not in tool.description for tool in tools.values())
            assert "reme.tee" in tools["python"].description
            assert tools["apply_patch"].description == app.job_manager.jobs["apply_patch"].description
            assert all(term in record for term in ("SUMMARY.md", "list_frontmatter", "update_frontmatter"))
            keys = tools["update_frontmatter"].input_schema["properties"]["key"]
            assert keys["type"] == "string" and "enum" not in keys
            schema = tools["reminder_outbox"].input_schema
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
            notice = await call("reminder_outbox", **add)
            key = notice["notice_id"]
            await call("reminder_outbox", action="mark_read", notice_id=key, ok=False)
            assert await call("reminder_outbox") == [notice]
            assert await call("reminder_outbox", include_read_hours=24) == [notice]
            cancelled = await call("reminder_outbox", action="cancel", notice_id=key)
            assert cancelled["status"] == "cancelled"
            assert await call("reminder_outbox") == []
            assert await call("reminder_outbox", include_read_hours=24) == []
            assert await call("reminder_outbox", status="all") == [cancelled]
            assert await call("reminder_outbox", notice_id=key) == [cancelled]
            assert await call("reminder_outbox", **add) == cancelled

        await batch(app, review)
        for backend in (wrapper, claude, codex):
            assert backend._session_options({})["native_tools"] is True
        assert wrapper.system_prompt == wrapper.prompt.get_prompt("base_system_prompt")
        assert "mark_read" in app.job_manager.jobs["reminder_inbox"].schema()["properties"]["action"]["enum"]
        assert "expected_generation" not in app.job_manager.jobs["shell"].schema()["properties"]


async def test_role_and_skills_are_local_to_each_concurrent_batch(make_app, monkeypatch):
    loads = []
    load = PromptHandler.load_skill

    def track(self, name):
        loads.append(name)
        return load(self, name)

    monkeypatch.setattr(PromptHandler, "load_skill", track)
    async with application(make_app) as app:
        agents = {key: await app.component("context_agent", key) for key in app.component_names("context_agent")}
        wrapper = await app.component("agent_wrapper")
        first, second = agents["review"], agents["auto-project"]
        assert first.agent_wrapper is second.agent_wrapper is wrapper
        assert first.skills != second.skills
        first.prompt.load_prompt_dict({"system_prompt": "Review this topic."})
        assert second.system_prompt != first.system_prompt
        catalog = await app.component("skill_catalog")
        assert all(a.skill_catalog is catalog for a in agents.values())

        async def render(agent):
            agent.active = SimpleNamespace(skills=await agent.skill_catalog.select(agent.skills))
            token = agent_tools.set(agent)
            try:
                await asyncio.sleep(0)
                return wrapper.system_prompt
            finally:
                agent_tools.reset(token)
                agent.active = None

        review, project, dream = await asyncio.gather(render(first), render(second), render(agents["auto-dream"]))
        assert RECORD in review and "reme-fs-mcp" not in review
        assert review.startswith("Review this topic.\n\n") and second.system_prompt not in review
        assert project.startswith(second.system_prompt) and "Review this topic." not in project
        assert RECORD in project and dream == project
        assert set(first.job_tools) == set(TOOLS)
        assert set(agents["auto-dream"].job_tools) == {*second.job_tools, "reminder_outbox"}
        assert len(second.job_tools) == 10
        assert "remefs://skills/builtin/reme-fs-mcp/SKILL.md" in project
        assert "reme-cli" not in dream
        assert sorted(loads) == ["reme-fs-mcp", "reme-record"]
        assert wrapper.system_prompt == wrapper.base_system_prompt


async def test_replacing_catalog_rebinds_agents_and_refreshes_builtins(make_app, monkeypatch):
    async with application(make_app) as app:
        first = await app.component("context_agent", "review")
        previous = await first.skill_catalog.select(first.skills)
        original = PromptHandler.load_skill

        def updated(self, name):
            return original(self, name) + b"\nNew version"

        monkeypatch.setattr(PromptHandler, "load_skill", updated)
        assert (await first.skill_catalog.select(first.skills))[0] is previous[0]
    async with application(make_app) as app:
        catalog = await app.component("skill_catalog")
        agents = {key: await app.component("context_agent", key) for key in app.component_names("context_agent")}
        assert all(agent.skill_catalog is catalog for agent in agents.values())
        assert not first.skill_catalog.is_started
        assert (await catalog.select(agents["review"].skills))[0].blob.data.endswith(b"New version")
        assert not previous[0].blob.data.endswith(b"New version")


async def test_custom_skill_invalid_header_and_removal_keep_batch_pending(make_app, tmp_path):
    path = tmp_path / "workspace/skills/custom/review/SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\nname: wrong\ndescription: Header\n---\nBody")
    async with application(make_app, skills=["custom/review"]) as app:
        agent = await pending_agent(app)
        with pytest.raises(ValueError, match="Expected name"):
            await agent.run()
        path.write_text("---\nname: review\ndescription: Repaired\n---\nBody")
        first, second = await asyncio.gather(*(agent.skill_catalog.select(agent.skills) for _ in range(2)))
        assert first[0] is second[0] and first[0].description == "Repaired"
        path.unlink()
        with pytest.raises(FileSystemError, match="not found"):
            await agent.run()
        assert await agent.inbox.has_pending()


@pytest.mark.parametrize(
    "shell",
    [
        {"steps": [{"backend": "fs_shell_step", "read_paths": ["global_dir"], "skill_roots": []}]},
        {"allowed_paths": ["remefs://global"]},
    ],
)
async def test_shell_grants_do_not_publish_unreadable_skills(make_app, shell):
    async with application(make_app, jobs={"shell": shell}) as app:
        agent = await pending_agent(app)
        agent.agent_wrapper.reply = AsyncMock()
        with pytest.raises(FileSystemError, match="not authorized"):
            await agent.run()
        agent.agent_wrapper.reply.assert_not_awaited()
        assert await agent.inbox.has_pending()


async def test_empty_skills_still_bind_catalog(make_app):
    async with application(make_app, skills=[]) as app:
        agent = await app.component("context_agent", "review")
        assert agent.skill_catalog is await app.component("skill_catalog")

        async def review(call, query, options):
            assert agent.agent_wrapper.system_prompt == agent.system_prompt
            assert agent.system_prompt != agent.agent_wrapper.base_system_prompt
            await call("shell", cmd=f"cat {RECORD}", ok=False)
            await call("read_inbox")

        await batch(app, review)


async def test_skill_scope_is_read_only_and_exact(make_app):
    async with application(make_app) as app:
        assert not (await invoke(app, "shell", cmd=f"cat {RECORD}")).success

        async def review(call, query, options):
            await call("read_inbox")
            assert (await call("shell", cmd="ls remefs://skills/builtin")).strip() == "reme-record"
            assert RECORD in await call("shell", cmd=f"stat {RECORD}")
            await call("shell", cmd=f"cat {RECORD.replace('reme-record', 'reme-cli')}", ok=False)
            await call("shell", cmd=f"cat {RECORD}/child", ok=False)
            await call("shell", cmd=f"echo bad > {RECORD}", ok=False)
            await call("apply_patch", patch=f"*** Begin Patch\n*** Delete File: {RECORD}\n*** End Patch", ok=False)
            denied = await call("python", code=f"reme.cat('{RECORD}')", ok=False)
            assert "not authorized" in denied
            assert "name: reme-record" in await call("shell", cmd=f"cat {RECORD} {SUMMARY}")

        await batch(app, review)
        agent = await pending_agent(app, 2)
        with pytest.raises(FileSystemError, match="not authorized"):
            await agent.run(allowed=["remefs://plugin"])
        assert await agent.inbox.has_pending()


async def test_custom_skill_changes_between_batches_only(make_app, storage):
    from reme.plugins.file_system.runtime.records import writable

    async with application(make_app, skills=["custom/review", "custom/review"], storage=storage) as app:
        agent = await app.component("context_agent", "review")
        path = RemePath.parse(CUSTOM)

        async def write(version):
            text = f"---\nname: review\ndescription: Description {version}\n---\nBody {version}"
            async with agent.file_system.files(scope=writable(path)) as files:
                await files.mkdir(path.parent, parents=True)
                await files.write_bytes(path, text.encode())

        await write(1)
        attempts = []

        async def review(call, query, options):
            await call("read_inbox")
            version = 1 if len(attempts) < 2 else 2
            prompt = agent.agent_wrapper.system_prompt
            assert prompt.count(CUSTOM) == 1 and f"Description {version}" in prompt
            assert "Body " not in prompt and "Body " not in query
            if not attempts:
                await write(2)
                await agent.skill_catalog.select(agent.skills)
            assert f"Body {version}" in await call("shell", cmd=f"cat {CUSTOM}")
            await call("shell", cmd=f"echo bad > {CUSTOM}", ok=False)
            attempts.append(version)
            if len(attempts) == 1:
                raise RuntimeError("retry")

        await batch(app, review)
        await batch(app, review, cursor=2)
        assert attempts == [1, 1, 2]


@pytest.mark.parametrize("skills", [["custom/../outside"], ["reme-record", "custom/reme-record"], ["/tmp/x"]])
async def test_bad_skill_references_are_rejected(make_app, skills):
    with pytest.raises(ValueError):
        application(make_app, skills=skills)


@pytest.mark.parametrize("language", ["zh-CN", "en"])
async def test_each_agent_inherits_the_role_and_loads_its_own_task(make_app, language):
    async with application(make_app, language=language) as app:
        agents = {key: await app.component("context_agent", key) for key in app.component_names("context_agent")}
        role = PromptHandler.for_class(ContextAgent, language).get_prompt("system_prompt")
        assert ("后台" if language == "zh-CN" else "background") in role
        assert "`read_inbox`" in role
        assert "reme_read_inbox" not in role and "mcp__reme__" not in role
        for detail in ("Context Agent", "SUMMARY.md", "reme-record", "reme-fs-mcp", "{path}", "{current_time}"):
            assert detail not in role
        for name, backend, english, chinese in (
            ("auto_memory", "memory", "session", "会话"),
            ("auto-dream", "dream", "global memory", "全局记忆"),
            ("auto-project", "project", "project", "项目"),
            ("review", "review", "plugin", "插件"),
        ):
            agent = agents[name]
            assert agent.backend == app.registry.resolve("context_agent", backend)
            assert type(agent).__module__ == (
                "review_plugin.components.review"
                if name == "review"
                else f"reme.plugins.auto_{backend}.components.agent"
            )
            task = agent.prompt.get_prompt("task")
            assert (chinese if language == "zh-CN" else english) in task
            assert agent.system_prompt == role
            assert "{memory_dir}/" in task and "SUMMARY.md" in task and "xxx.md" in task
            assert "`read_inbox`" not in task and "{current_time}" not in task
            assert ("DRAFT.md" in task) == (name == "auto-dream")
            if name == "auto-dream":
                assert "description" in task and "memory_tags" in task
                assert ('"草稿"' if language == "zh-CN" else '"draft"') in task


@pytest.mark.parametrize("prompts", [None, {}, {"task": "  "}, {"task_zh": "整理消息"}])
async def test_plugin_agent_requires_its_own_default_task(make_app, monkeypatch, prompts):
    parse = PromptHandler._parse_prompt_file

    def without_task(path):
        return prompts if path.name == "review.yaml" else parse(path)

    monkeypatch.setattr(PromptHandler, "_parse_prompt_file", staticmethod(without_task))
    with pytest.raises(ValueError, match="ReviewAgent must define a non-empty 'task'"):
        async with application(make_app, language="zh"):
            pytest.fail("A missing default task must prevent startup")


@pytest.mark.parametrize("language,expected", [("zh-CN", "本地角色"), ("en", "Local role")])
async def test_subclass_yaml_can_replace_the_inherited_role(make_app, monkeypatch, language, expected):
    parse = PromptHandler._parse_prompt_file

    def with_role(path):
        data = parse(path)
        if path.name == "review.yaml":
            return {**data, "system_prompt": "Local role", "system_prompt_zh": "本地角色"}
        return data

    monkeypatch.setattr(PromptHandler, "_parse_prompt_file", staticmethod(with_role))
    async with application(make_app, language=language) as app:
        agent = await app.component("context_agent", "review")

        async def review(call, query, options):
            assert agent.agent_wrapper.system_prompt.startswith(expected + "\n\n")
            assert RECORD in agent.agent_wrapper.system_prompt and ROOT in query
            assert "`read_inbox`" not in agent.agent_wrapper.system_prompt
            await call("read_inbox")

        await batch(app, review)


async def test_task_override_is_the_entire_query_and_renders_only_known_variables(make_app):
    template = '[sample] {"json": true} {unknown} {path.name} {path} {memory_dir} {agent_name}'
    args = {"agent_name": "review"}
    async with application(make_app, timezone="Asia/Kathmandu") as app:
        initial = (await invoke(app, "manage_agent", action="get_task", **args)).answer
        assert initial["source"] == "default" and "{memory_dir}" in initial["task"]
        result = await invoke(app, "manage_agent", action="update_task", task=template, **args)
        assert result.success and result.answer["task"] == template

    async with application(make_app, timezone="Asia/Kathmandu") as app:
        saved = (await invoke(app, "manage_agent", action="get_task", **args)).answer
        assert saved["source"] == "workspace" and saved["task"] == template

        async def review(call, query, options):
            agent = await app.component("context_agent", "review")
            assert agent.agent_wrapper.system_prompt.startswith(agent.system_prompt)
            assert "`read_inbox`" in agent.system_prompt and "[sample]" not in agent.system_prompt
            assert query == template.replace("{path}", SUMMARY).replace("{memory_dir}", ROOT).replace(
                "{agent_name}", "review"
            )
            await call("read_inbox")

        await batch(app, review)
        assert (await invoke(app, "manage_agent", action="reset_task", **args)).answer == initial


async def test_retries_share_one_budget_but_never_share_read_access(make_app):
    async with application(make_app) as app:
        agent = await app.component("context_agent", "review")
        await agent.manage_task("update_task", task="Review {path}")
        attempts = []

        async def review(call, query, options):
            args = options["injected_job_kwargs"]
            assert not agent.active.opened
            if attempts:
                assert not (await invoke(app, "read_inbox", **attempts[-1])).success
            attempts.append(args)
            if len(attempts) == 1:
                await call("read_inbox")
                raise TimeoutError("provider timeout")
            if len(attempts) == 2:
                assert query == f"Review {SUMMARY}"
                await agent.active.read()
                await call("reminder_outbox", action="add", priority="P1", content="premature", ok=False)
                return
            assert len(attempts) == 3 and "`read_inbox`" in query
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
        agent = await app.component("context_agent", "review")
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
