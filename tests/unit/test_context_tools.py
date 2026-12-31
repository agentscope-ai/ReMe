"""Exercise the tools bound to an active batch without sending anything to a model."""

import asyncio
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from jsonschema import Draft202012Validator
from native_cases import bind_component, bound_tool, invoke, restart, storage_components

from reme_app.utils import PromptHandler
from reme.core.workspace import load_skill
from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.schema import Page
from reme.plugins.context.components.agent.context import ContextAgent
from reme.plugins.context.components.agent.run import ContextRun
from reme_app.components.agent_wrapper.claude_code import CcAgentWrapper
from reme_app.components.agent_wrapper.codex import CodexAgentWrapper
from reme.core.tools import validate_job_arguments
from reme.plugins.file_system.documents.markdown import editable_frontmatter

pytestmark = pytest.mark.usefixtures("review_plugin")
ROOT = "remefs://plugin/review"
SUMMARY = f"{ROOT}/SUMMARY.md"
TOOLS = ["read_inbox", "shell", "python", "apply_patch", "list_frontmatter", "update_frontmatter", "reminder_outbox"]
RECORD = "remefs://skills/builtin/reme-record/SKILL.md"
CUSTOM = "remefs://skills/custom/review/SKILL.md"


def application(make_app, tools=TOOLS, *, preset="default", skills=("reme-record",), storage="local", **kwargs):
    agent = {
        "backend": "review",
        "refs": {"agent_wrapper": "default", "personal": "remy"},
        "settings": {"inbox": {"min_items": 1}, "job_tools": tools, "skills": list(skills)},
    }
    return make_app(
        preset,
        plugins=["context", "test-review"],
        components={
            "context_agent": {"review": agent},
            **storage_components(storage),
            **kwargs.pop("components", {}),
        },
        **kwargs,
    )


async def pending_agent(app, cursor=1):
    agent = await app.component("context_agent", "review")
    page = Page(items=[{"title": "test"}], next_cursor={"id": cursor})
    await agent.inbox.collect(SimpleNamespace(name="test", fetch=AsyncMock(return_value=page)))
    return agent


def inbox_description(options):
    return next(tool.description for tool in options["bound_tools"] if tool.full_name == "app.read_inbox")


async def batch(app, review, *, cursor=1, allowed=None):
    agent = await pending_agent(app, cursor)
    wrapper = agent.agent_wrapper

    async def reply_stream(query, **options):
        tools = {tool.name: tool for tool in options["bound_tools"]}

        async def call(name, *, ok=True, **args):
            result = await tools[name].invoke(args)
            assert result.success is ok, (name, args, result.answer)
            return result.answer if result.success else result.metadata["error"]["message"]

        try:
            await review(call, query, options)
        except AssertionError as exc:
            # Keep test failures out of the agent's retry loop.
            pytest.fail(str(exc))
        result = wrapper._reply_result(session_id="batch", result="done", raw={})
        yield wrapper._reply_end(result, turn_id="turn")

    wrapper._reply_stream = reply_stream
    assert await agent.run(allowed=allowed) == "completed"


async def test_agent_owns_its_inbox_and_task_across_restart(make_app, storage):
    root = RemePath.parse("remefs://agents/review")
    async with application(make_app, storage=storage) as app:
        agent = await pending_agent(app)
        project = await app.component("context_agent", "auto_project")
        await project.control.switch(False)
        assert agent.control.enabled
        assert agent.root == agent.inbox.root == root
        assert agent.inbox.control is agent.control
        assert agent.control.path == root.child("agent.json")
        assert agent.inbox.state_path == root.child("inbox.json")
        assert agent.task_path() == root.child("TASK.md")
        await agent.manage_task("update_task", task="Review pending events.")
        assert not (await invoke(app, "shell", cmd=f"cat {root}/TASK.md")).success
        assert str(project.inbox.root) == "remefs://agents/auto_project"
        assert str(agent.personal.inbox.root) == "remefs://agents/remy"

    async with restart(app) as app:
        project = await app.component("context_agent", "auto_project")
        assert not project.control.enabled
        assert not await project.inbox.has_pending()
        agent = await app.component("context_agent", "review")
        assert agent.control.enabled
        assert await agent.inbox.has_pending()
        assert await agent.manage_task("get_task") == {"source": "workspace", "task": "Review pending events."}


async def test_completed_batch_leaves_reminder_pending_for_external_assistant(make_app):
    async with application(make_app) as app:

        async def review(call, query, options):
            await call("reminder_outbox", action="add", priority="P1", content="Check the release")

        await batch(app, review)
        sender = await app.component("context_agent", "review")
        remy = await app.component("context_agent", "remy")
        assert sender.personal is remy
        inactive = {"_context_agent": remy.name, "_context_run_id": "stale"}
        with pytest.raises(PermissionError, match="Inactive context task"), bound_tool(app, "read_inbox", **inactive):
            pytest.fail("an inactive context task was authorized")
        assert not await sender.inbox.has_pending()
        (notice,) = (await invoke(app, "reminder_inbox")).answer
        assert notice["source"] == sender.name and notice["status"] == "pending"
        assert await remy.inbox.manage() == [notice]

    async with restart(app) as app:
        assert (await invoke(app, "reminder_inbox")).answer == [notice]
        result = await invoke(app, "reminder_inbox", action="mark_read", notice_id=notice["notice_id"])
        assert result.answer["status"] == "read"
        assert result.answer["delivered_at"] is None and result.answer["user_read_at"] is None
        assert (await invoke(app, "reminder_inbox")).answer == []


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


async def test_batch_uses_regular_file_grants_without_reading_inbox(make_app, storage):
    other = "remefs://global/other.md"
    async with application(make_app, storage=storage, tools=[*TOOLS, "traverse"], skills=[]) as app:

        async def review(call, query, options):
            index = await app.component("keyword_index")
            fs = index.file_system
            before = fs.source_epoch
            assert not (await call("shell", cmd=f"cat {SUMMARY}")).strip()
            assert fs.source_epoch == before
            await call("shell", cmd=f"echo first > {other}")
            assert fs.source_epoch > before
            before = fs.source_epoch
            await call("python", code=f"reme.tee('-a', '{other}', stdin='second')")
            assert fs.source_epoch > before
            assert await call("shell", cmd=f"cat {other}") == "first\nsecond"
            script = f"print(reme.stat('-c', '%s', '{other}'), end='')"
            assert (await call("shell", cmd=f'python -c "{script}"')).strip() == "12"

            await call("traverse", path=other)
            await call("shell", cmd=f"echo draft > {SUMMARY}")
            await call("shell", cmd=f"sed -i 's/draft/review/' {SUMMARY}")
            assert await call("shell", cmd=f"cat {SUMMARY}") == "review\n"
            await call("python", code=f"reme.rm('{SUMMARY}')")
            await call("shell", cmd=f"cat {SUMMARY}", ok=False)
            await call("python", code=f"reme.tee('{SUMMARY}', stdin='verified')")
            assert await call("shell", cmd=f"cat {SUMMARY}") == "verified"

        async def restricted(call, query, options):
            await call("shell", cmd=f"echo updated > {SUMMARY}")
            assert await call("shell", cmd=f"cat {SUMMARY}") == "updated\n"
            await call("shell", cmd=f"cat {other}", ok=False)
            await call("shell", cmd=f"echo denied > {other}", ok=False)
            error = await call("python", code=f"reme.tee('{other}', stdin='denied')", ok=False)
            assert "not authorized" in error
            patch = f"*** Begin Patch\n*** Delete File: {other}\n*** End Patch"
            await call("apply_patch", patch=patch, ok=False)
            await call("traverse", path=other, ok=False)
            await call("list_frontmatter", path=other, ok=False)
            await call("update_frontmatter", path=other, key="title", value="denied", ok=False)

        await batch(app, review)
        await batch(app, restricted, cursor=2, allowed=[ROOT])
        assert (await invoke(app, "shell", cmd=f"cat {other}")).answer == "first\nsecond"


async def test_shell_only_agent_can_use_wasi_across_directories(make_app):
    async with application(make_app, tools=["read_inbox", "shell"]) as app:

        async def review(call, query, options):
            await call("read_inbox")
            await call("shell", cmd=f"echo written > {ROOT}/note.md")
            for name in ("python", "python3"):
                target = f"remefs://global/{name}.md"
                script = f"reme.tee('{target}', stdin=reme.cat('{ROOT}/note.md'))"
                await call("shell", cmd=f'{name} -c "{script}"')
                assert await call("shell", cmd=f"cat {target}") == "written\n"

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
        assert validate_job_arguments(options) == options
    for invalid in (ROOT, ["/tmp/note.md"], ["project/team"], {ROOT}):
        with pytest.raises(ValueError):
            validate_job_arguments({"_allowed_paths": invalid})
    with pytest.raises(ValueError, match="Invalid injected"):
        validate_job_arguments({"_agent_tool": True})


async def test_runtime_grants_can_only_narrow_configured_paths(make_app):
    allowed = "remefs://project/a"
    other = "remefs://project/b"
    settings = {"job_tools": ["shell"], "injected_job_kwargs": {"_allowed_paths": [allowed]}}
    async with make_app("default", components={"agent_wrapper": {"default": {"settings": settings}}}) as app:
        patch = "*** Begin Patch\n*** Add File: " + allowed + "/note.md\n+ok\n*** End Patch"
        assert (await app.call("apply_patch", patch=patch)).success
        wrapper = await app.component("agent_wrapper")
        for roots, visible in [([allowed], True), ([other], False), ([], False)]:
            with wrapper._invocation({"injected_job_kwargs": {"_allowed_paths": roots}}) as options:
                (tool,) = options["bound_tools"]
                result = await tool.invoke({"cmd": f"cat {allowed}/note.md"})
                assert ("ok" in str(result.answer)) is visible
                with pytest.raises(ValueError, match="Private"):
                    await tool.invoke({"_allowed_paths": [other]})

        # Later edits to the role must not widen the grant of an active turn.
        with wrapper._invocation({"injected_job_kwargs": {"_allowed_paths": [other]}}) as options:
            (tool,) = options["bound_tools"]
            wrapper.settings.injected_job_kwargs["_allowed_paths"].append(other)
            result = await tool.invoke({"cmd": f"echo changed > {other}/note.md"})
            assert not result.success
            assert result.metadata["reme_shell"]["error"]["code"] == "permission_denied"


async def test_agent_tool_decodes_only_indexed_tag_arrays_once(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        path = "remefs://project/Orchid/stats.md"
        patch = f"*** Begin Patch\n*** Add File: {path}\n+ok\n*** End Patch"
        assert (await app.call("apply_patch", patch=patch)).success
        with bound_tool(app, "update_frontmatter") as tool:

            async def update(value, key="memory_tags"):
                return await tool.invoke({"path": path, "key": key, "value": value})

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
        with bound_tool(app, "traverse", _allowed_paths=[root]) as tool:

            async def traverse(value):
                return await tool.invoke({"path": value})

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


async def test_batch_patch_and_frontmatter_use_regular_file_rules(make_app):
    async with application(make_app) as app:

        async def review(call, query, options):
            async def patch(edit, ok=True):
                return await call("apply_patch", patch=f"*** Begin Patch\n{edit}\n*** End Patch", ok=ok)

            old, new = f"{ROOT}/old.md", "remefs://project/other/new.md"
            add = f"*** Add File: {old}\n+old"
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
            await call("update_frontmatter", path=SUMMARY, key="title", value="bad", ok=False)
            await patch(add, ok=False)
            await patch(f"*** Add File: {SUMMARY}\n+overwrite", ok=False)
            await patch(f"*** Delete File: {SUMMARY}")
            await patch(f"*** Add File: {SUMMARY}\n+index")
            moved = "remefs://resource/index.txt"
            await patch(f"*** Update File: {SUMMARY}\n*** Move to: {moved}\n@@\n index")
            assert await call("shell", cmd=f"cat {moved}") == "index\n"
            await call("update_frontmatter", path=moved, key="title", value="bad", ok=False)
            await patch(f"*** Update File: {moved}\n*** Move to: {SUMMARY}\n@@\n index")

            await patch(f"*** Update File: {old}\n*** Move to: {new}\n@@\n-old\n+new")
            await call("shell", cmd=f"cat {old}", ok=False)
            await patch(f"*** Update File: {new}\n@@\n-description: keep\n+description: revised")
            await call("update_frontmatter", path=new, key="custom", value={"x": [1, True]})
            (item,) = (await call("list_frontmatter", path="remefs://project/other"))["items"]
            assert item["path"] == new
            assert item["frontmatter"] == {
                "description": "revised",
                "memory_tags": ["keep"],
                "custom": {"x": [1, True]},
            }
            note = await call("shell", cmd=f"cat {new}")
            assert note.endswith("new\n")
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
    async with make_app(
        "default_as", language=language, components={"agent_wrapper": {"default": {"settings": config}}}
    ) as app:
        wrapper = await app.component("agent_wrapper")
        wrapper.as_llm.model = AsyncMock(model="test", context_size=200000)
        monkeypatch.setattr(wrapper, "_create_agent", lambda **kwargs: kwargs)
        with wrapper._invocation({}) as options:
            agent, _ = await wrapper._build_agent("hello", **options)
            claude = bind_component(app, CcAgentWrapper(settings=config))._build_options(**options)
            codex = bind_component(app, CodexAgentWrapper(settings=config))._thread_options(options)
        assert agent["system_prompt"] == claude.system_prompt["prompt"] == "Test prompt"
        assert agent["injection_config"].inject_runtime_state
        assert "CLAUDE_CODE_SIMPLE" not in claude.env
        assert "project_doc_max_bytes" not in codex["config"]
        assert codex["base_instructions"] == agent["system_prompt"]
        assert "developer_instructions" not in codex


@pytest.mark.parametrize("language", ["en", "zh"])
async def test_sdk_descriptions_and_sender_schema_are_batch_local(make_app, monkeypatch, language):
    async with application(make_app, preset="default_as", language=language) as app:
        default = await app.component("agent_wrapper")
        wrapper = (await app.component("context_agent", "review")).agent_wrapper
        assert wrapper is not default and wrapper.as_llm is default.as_llm
        claude = bind_component(
            app,
            CcAgentWrapper(
                settings={
                    "native_tools": True,
                    "tools": ["Bash"],
                    "allowed_tools": ["Bash"],
                    "extra_args": {"tools": "Bash"},
                    "mcp_servers": {"external": {"command": "unused"}},
                },
            ),
        )
        codex = bind_component(app, CodexAgentWrapper(settings={"native_tools": True}))
        wrapper.as_llm.model = AsyncMock(model="test", context_size=200000)
        monkeypatch.setattr(wrapper, "_create_agent", lambda **kwargs: kwargs)
        captured = []
        monkeypatch.setattr("claude_agent_sdk.create_sdk_mcp_server", lambda **kw: captured.extend(kw["tools"]) or {})

        async def review(call, query, options):
            assert options["isolated"] and not options["native_tools"]
            assert options.keys().isdisjoint({"job_tools", "injected_job_kwargs", "_tool_lease"})
            assert [tool.name for tool in options["bound_tools"]] == TOOLS
            agent, _ = await wrapper._build_agent(query, **options)
            shared = {key: options[key] for key in ("system_prompt", "isolated", "native_tools", "bound_tools")}
            sdk = claude._build_options(**(claude.kwargs | shared))
            thread = codex._thread_options(shared)
            base = PromptHandler.for_class(ContextAgent, language).get_prompt("system_prompt")
            assert "`read_inbox`" in base and "`read_inbox`" not in query
            assert wrapper.base_system_prompt == base != default.base_system_prompt
            record = load_skill("reme-record", wrapper.prompt.language).decode()
            fields, body = editable_frontmatter(record)
            intro = PromptHandler.for_class(ContextAgent, language).get_prompt("skill_instructions")
            assert intro.startswith("## 可用的 ReMe 技能" if language == "zh" else "## Available ReMe skills")
            assert "ReMe Shell" in intro and "cat <path>" in intro
            assert "reme_shell" not in intro and "mcp__reme__shell" not in intro
            expected = f"{intro}\n\n- name: reme-record\n  description: {fields['description']}\n  path: {RECORD}"
            assert agent["system_prompt"] == sdk.system_prompt["prompt"] == thread["base_instructions"] == base
            assert RECORD not in base and RECORD not in query
            assert thread["ephemeral"] is True
            assert sdk.tools == sdk.skills == sdk.plugins == []
            assert sdk.extra_args == {"no-session-persistence": None} and sdk.session_store is None
            assert sdk.strict_mcp_config and set(sdk.mcp_servers) == {"reme"}
            assert not agent["injection_config"].inject_runtime_state
            assert sdk.env["CLAUDE_CODE_SIMPLE"] == "1"
            assert sdk.verbatim_prompts and sdk.setting_sources == [] and not sdk.add_dirs and not sdk.hooks
            assert sdk.env["ENABLE_TOOL_SEARCH"] == "false"
            assert {f"mcp__reme__{name}" for name in TOOLS} == set(sdk.allowed_tools)
            assert body.strip() not in query and ROOT in query
            assert body.strip() not in base and ROOT not in base
            assert record.strip() in await call("shell", cmd=f"cat {RECORD}")
            tools = {tool.name.removeprefix("reme_"): tool for tool in agent["toolkit"].tool_groups[0].tools}
            assert set(tools) == {tool.name for tool in captured} == set(TOOLS)
            assert "ReMe Shell" in tools["shell"].description
            for tool in captured:
                assert tool.description == tools[tool.name].description
                assert tool.input_schema == tools[tool.name].input_schema
                Draft202012Validator.check_schema(tool.input_schema)
            inbox = tools["read_inbox"].description
            assert expected in inbox and body.strip() not in inbox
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
        for backend in (default, claude, codex):
            with backend._invocation({}) as ordinary:
                assert ordinary["native_tools"] == backend.settings.native_tools and not ordinary["isolated"]
                assert ordinary["system_prompt"] == backend.base_system_prompt
        assert "mark_read" in app.job_manager.jobs["reminder_inbox"].schema()["properties"]["action"]["enum"]
        assert "expected_generation" not in app.job_manager.jobs["shell"].schema()["properties"]


async def test_role_and_skills_are_local_to_each_concurrent_batch(make_app, monkeypatch):
    loads = []
    load = load_skill

    def track(name, language):
        loads.append(name)
        return load(name, language)

    parse = PromptHandler._parse_prompt_file

    def with_role(path):
        data = parse(path)
        if path.name == "review.yaml":
            return {**data, "system_prompt": "Review this topic."}
        if path.name == "dream.yaml":
            return {**data, "system_prompt": "Review personal preferences."}
        return data

    monkeypatch.setattr(PromptHandler, "_parse_prompt_file", staticmethod(with_role))
    monkeypatch.setattr("reme.plugins.context.components.skill_catalog.local.load_skill", track)
    async with application(make_app) as app:
        agents = [await app.component("context_agent", name) for name in ("review", "auto_project", "auto_dream")]
        first, second, third = agents
        default = await app.component("agent_wrapper")
        assert len({default, *(agent.agent_wrapper for agent in agents)}) == 4
        assert all(agent.agent_wrapper.app_server is default.app_server for agent in agents)
        assert first.system_prompt == "Review this topic."
        assert third.system_prompt == "Review personal preferences."
        assert len({agent.system_prompt for agent in agents}) == 3
        assert set(first.job_tools) == set(TOOLS)
        assert set(third.job_tools) == {*second.job_tools, "reminder_outbox"}
        assert len(second.job_tools) == 10
        catalog = await app.component("skill_catalog")
        assert all(agent.skill_catalog is catalog for agent in agents)
        overlap = asyncio.Barrier(len(agents))

        async def render(agent):
            wrapper = agent.agent_wrapper

            async def reply_stream(query, **options):
                await overlap.wait()
                assert query == agent.name
                assert options["system_prompt"] == wrapper.base_system_prompt == agent.system_prompt
                assert options["isolated"] and not options["native_tools"]
                assert [tool.name for tool in options["bound_tools"]] == agent.job_tools
                outcome = wrapper._reply_result(session_id=agent.name, result=inbox_description(options), raw={})
                yield wrapper._reply_end(outcome, turn_id=agent.name)

            monkeypatch.setattr(wrapper, "_reply_stream", reply_stream)
            agent.active = ContextRun(
                agent=agent,
                refs=[],
                path=RemePath.parse(SUMMARY),
                query=agent.name,
                allowed=None,
                inputs=[],
                skills=await catalog.select(agent.skills),
                long_lines={},
            )
            try:
                return (await agent._reply(agent.active))["result"]
            finally:
                agent.active = None

        review, project, dream = await asyncio.gather(*(render(agent) for agent in agents))
        assert RECORD in review and "reme-fs-mcp" not in review
        assert RECORD in project and RECORD in dream
        assert "remefs://skills/builtin/reme-fs-mcp/SKILL.md" in project
        assert "reme-cli" not in dream
        assert sorted(loads) == ["reme-fs-mcp", "reme-record"]
        with default._invocation({}) as ordinary:
            assert ordinary["system_prompt"] == default.base_system_prompt
            assert not ordinary["isolated"] and not ordinary["bound_tools"]


async def test_replacing_catalog_rebinds_agents_and_refreshes_builtins(make_app, monkeypatch):
    async with application(make_app) as app:
        first = await app.component("context_agent", "review")
        previous = await first.skill_catalog.select(first.skills)
        original = load_skill

        def updated(name, language):
            return original(name, language) + b"\nNew version"

        monkeypatch.setattr("reme.plugins.context.components.skill_catalog.local.load_skill", updated)
        assert (await first.skill_catalog.select(first.skills))[0] is previous[0]
    async with restart(app) as app:
        catalog = await app.component("skill_catalog")
        agents = {key: await app.component("context_agent", key) for key in app.component_names("context_agent")}
        assert all(agent.skill_catalog is catalog for agent in agents.values() if isinstance(agent, ContextAgent))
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
    "options",
    [
        {"components": {"skill_catalog": {"default": {"settings": {"skill_roots": ["remefs://skills/custom"]}}}}},
        {"jobs": {"shell": {"allowed_paths": ["remefs://global"]}}},
    ],
)
async def test_explicit_path_limits_do_not_publish_unreadable_skills(make_app, options):
    async with application(make_app, **options) as app:
        agent = await pending_agent(app)
        agent.agent_wrapper.reply = AsyncMock()
        with pytest.raises(FileSystemError, match="not authorized"):
            await agent.run()
        agent.agent_wrapper.reply.assert_not_awaited()
        assert await agent.inbox.has_pending()


async def test_skill_can_be_read_without_cat(make_app):
    shell = {"steps": [{"backend": "fs_shell_step", "settings": {"commands": ["head"]}}]}
    async with application(make_app, jobs={"shell": shell}) as app:

        async def review(call, query, options):
            assert RECORD in inbox_description(options)
            await call("shell", cmd=f"cat {RECORD}", ok=False)
            assert "name: reme-record" in await call("shell", cmd=f"head -n 3 {RECORD}")

        await batch(app, review)


async def test_empty_skills_still_bind_catalog(make_app):
    async with application(make_app, skills=[]) as app:
        agent = await app.component("context_agent", "review")
        assert agent.skill_catalog is await app.component("skill_catalog")

        async def review(call, query, options):
            assert options["system_prompt"] == agent.system_prompt == agent.agent_wrapper.base_system_prompt
            assert RECORD not in inbox_description(options)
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
            assert options["system_prompt"] == agent.system_prompt == agent.agent_wrapper.base_system_prompt
            assert CUSTOM not in agent.system_prompt
            inbox = inbox_description(options)
            assert inbox.count(CUSTOM) == 1 and f"Description {version}" in inbox
            assert "Body " not in inbox and "Body " not in query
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


@pytest.mark.parametrize("language", ["zh", "en"])
async def test_each_agent_inherits_the_role_and_loads_its_own_task(make_app, language):
    async with application(make_app, language=language) as app:
        agents = {key: await app.component("context_agent", key) for key in app.component_names("context_agent")}
        role = PromptHandler.for_class(ContextAgent, language).get_prompt("system_prompt")
        assert ("后台" if language == "zh" else "background") in role
        assert "`read_inbox`" in role
        assert "reme_read_inbox" not in role and "mcp__reme__" not in role
        for detail in ("Context Agent", "SUMMARY.md", "reme-record", "reme-fs-mcp", "{path}", "{current_time}"):
            assert detail not in role
        for name, backend, english, chinese in (
            ("auto_memory", "memory", "session", "会话"),
            ("auto_dream", "dream", "global memory", "全局记忆"),
            ("auto_project", "project", "project", "项目"),
            ("review", "review", "plugin", "插件"),
        ):
            agent = agents[name]
            assert agent.backend == backend
            assert type(agent).__module__ == (
                "review_plugin.components.review"
                if name == "review"
                else f"reme.plugins.context.components.agent.{backend}"
            )
            task = agent.prompt.get_prompt("task")
            assert (chinese if language == "zh" else english) in task
            assert agent.system_prompt == agent.agent_wrapper.base_system_prompt == role
            assert "{memory_dir}/" in task and "SUMMARY.md" in task and "xxx.md" in task
            assert "`read_inbox`" not in task and "{current_time}" not in task
            assert ("DRAFT.md" in task) == (name == "auto_dream")
            if name == "auto_dream":
                assert "description" in task and "memory_tags" in task
                assert ('"草稿"' if language == "zh" else '"draft"') in task


@pytest.mark.parametrize("prompts", [None, {}, {"task": "  "}, {"task_zh": "整理消息"}])
async def test_plugin_agent_requires_its_own_default_task(make_app, monkeypatch, prompts):
    parse = PromptHandler._parse_prompt_file

    def without_task(path):
        return prompts if path.name == "review.yaml" else parse(path)

    monkeypatch.setattr(PromptHandler, "_parse_prompt_file", staticmethod(without_task))
    with pytest.raises(ValueError, match="ReviewAgent must define a non-empty 'task'"):
        async with application(make_app, language="zh"):
            pytest.fail("A missing default task must prevent startup")


@pytest.mark.parametrize("language,expected", [("zh", "本地角色"), ("en", "Local role")])
async def test_subclass_yaml_can_replace_the_inherited_role(make_app, monkeypatch, language, expected):
    parse = PromptHandler._parse_prompt_file

    def with_role(path):
        data = parse(path)
        if path.name == "review.yaml":
            return {**data, "system_prompt": "Local role", "system_prompt_zh": "本地角色"}
        return data

    monkeypatch.setattr(PromptHandler, "_parse_prompt_file", staticmethod(with_role))
    async with application(make_app, language=language) as app:

        async def review(call, query, options):
            assert options["system_prompt"] == expected
            assert RECORD in inbox_description(options) and ROOT in query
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

    async with restart(app) as app:
        saved = (await invoke(app, "manage_agent", action="get_task", **args)).answer
        assert saved["source"] == "workspace" and saved["task"] == template

        async def review(call, query, options):
            agent = await app.component("context_agent", "review")
            assert options["system_prompt"] == agent.system_prompt
            assert "`read_inbox`" in agent.system_prompt and "[sample]" not in agent.system_prompt
            assert query == template.replace("{path}", SUMMARY).replace("{memory_dir}", ROOT).replace(
                "{agent_name}", "review"
            )
            await call("read_inbox")

        await batch(app, review)
        assert (await invoke(app, "manage_agent", action="reset_task", **args)).answer == initial


async def test_retry_revokes_old_tools_and_can_finish_without_reading_again(make_app):
    async with application(make_app) as app:
        agent = await app.component("context_agent", "review")
        await agent.manage_task("update_task", task="Review {path}")
        attempts = []

        async def review(call, query, options):
            assert query == f"Review {SUMMARY}"
            if attempts:
                previous_call, previous_run = attempts[-1]
                with pytest.raises(PermissionError, match="expired"):
                    await previous_call("read_inbox")
                stale = await invoke(app, "read_inbox", _context_agent=agent.name, _context_run_id=previous_run)
                assert not stale.success
            attempts.append((call, agent.active.run_id))
            if len(attempts) == 1:
                await call("read_inbox")
                raise TimeoutError("provider timeout")
            notice = await call("reminder_outbox", action="add", priority="P1", content="Follow up")
            assert notice["notice_id"]

        await batch(app, review)
        assert len(attempts) == 2
        assert not await agent.inbox.has_pending()
        with pytest.raises(PermissionError, match="expired"):
            await attempts[-1][0]("read_inbox")


@pytest.mark.parametrize("status", ["completed", "waiting", "interrupted", "failed"])
async def test_reply_status_controls_retry_and_ack_without_inbox_reads(make_app, status):
    async with application(make_app) as app:
        agent = await pending_agent(app)
        agent.agent_wrapper.reply = AsyncMock(return_value={"status": status})
        assert await agent.run() == status
        assert agent.agent_wrapper.reply.await_count == (3 if status == "failed" else 1)
        assert await agent.inbox.has_pending() is (status != "completed")


@pytest.mark.parametrize("error", [PermissionError, asyncio.CancelledError])
async def test_denial_and_cancellation_stop_retries(make_app, error):
    async with application(make_app) as app:
        agent = await pending_agent(app)
        agent.agent_wrapper.reply = AsyncMock(side_effect=error)
        with pytest.raises(error):
            await agent.run()
        agent.agent_wrapper.reply.assert_awaited_once()
        assert await agent.inbox.has_pending()
        assert agent.active is agent.control.running is None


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
            side_effect=[{"status": "failed"}, OSError("connection lost"), TimeoutError("last attempt")]
        )
        with pytest.raises(TimeoutError, match="last attempt"):
            await agent.run()
        assert agent.agent_wrapper.reply.await_count == 3
        assert await agent.inbox.has_pending()
        assert agent.active is agent.control.running is None
