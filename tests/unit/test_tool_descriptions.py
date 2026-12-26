"""The public service and scoped model tools share localized definitions."""

import json
import re
from unittest.mock import AsyncMock, patch

import pytest
from jsonschema import Draft202012Validator

from reme.components.client.http import HttpClient
from reme.components.client.transfer import TransferTool
from reme.core.job_scope import agent_tool_definition, agent_tools, visible_jobs
from reme.components.file_system.shell.registry import PYTHON_COMMANDS
from reme.services import create_service
from reme.services.mcp.bridge import local_mcp_server
from reme.utils.prompt import PromptHandler, localized_schema


def argument_examples(description):
    return [json.loads(raw) for raw in re.findall(r"`({[^`\n]*})`", description)]


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["zh-CN", "en"])
async def test_public_tool_descriptions(make_app, tmp_path, language):
    zh = language == "zh-CN"
    app = make_app("default", language=language, enable_logo=False)
    service = create_service(app)
    service.build_service(app)
    service.add_jobs(app)
    paths = service.api.openapi()["paths"]
    tools = {t.name: t for t in await service.mcp_server.list_tools()}
    jobs = app.context.jobs
    public = set(visible_jobs(app.context, allow_streams=False))
    assert len(public) == 17 and {"list_frontmatter", "manage_agent"} <= public
    assert set(tools) == {"reme_" + name for name in public - {"upload", "download"}}
    recipient = tools["reme_manage_reminder"].parameters
    assert set(recipient["properties"]) == {"action", "status", "notice_id"}
    assert recipient["properties"]["action"]["enum"] == ["list", "mark_read"]
    assert not re.search("cancel|include_read_hours|content|priority", json.dumps(recipient["allOf"]))
    recipient_validator = Draft202012Validator(recipient)
    assert recipient_validator.is_valid({})
    assert recipient_validator.is_valid({"notice_id": "NOTICE_ID", "status": "read"})
    assert not recipient_validator.is_valid({"action": "mark_read", "notice_id": "NOTICE_ID", "status": "pending"})
    assert not recipient_validator.is_valid({"include_read_hours": 24})
    for name in public | {"read_inbox"}:
        job = jobs[name]
        text = job.description
        assert text and bool(re.search(r"[\u4e00-\u9fff]", text)) == zh
        assert not re.search(r"^\[\w+\]", text, re.M)
        # The task editor documents the exact placeholders available to users.
        expected = (
            {"{path}", "{memory_dir}", "{project_name}", "{agent_name}", "{harness}", "{session_id}"}
            if name == "manage_agent"
            else set()
        )
        assert set(re.findall(r"\{\w+\}", text)) == expected
        assert "description_zh" not in json.dumps(job.parameters)
        examples = argument_examples(text)
        if name in ("shell", "python"):
            # Run each example once per access mode below. Both translations must supply the same commands.
            original = PromptHandler.for_class(job.single_step.implementation, "").prompt_format(
                name + "_description", writable=True
            )
            assert examples == argument_examples(original)
            assert text.split("```")[1::2] == original.split("```")[1::2]
        if name == "list_frontmatter":
            assert all(f"`{field}`" in text for field in ("filename", "path", "frontmatter"))
            assert [example["path"] for example in examples] == [
                "remefs://project/mailer",
                "remefs://project/mailer/mon.md",
            ]
        if name == "health_check":
            assert examples == [{}]
        elif name == "help":
            assert examples == [{}, {"job": "python"}]
        elif name not in {"apply_patch", "version"}:
            assert examples, name
        local = TransferTool(name, tmp_path, job=job) if name in {"upload", "download"} else None
        validator = Draft202012Validator(local.parameters if local else job.parameters)
        for arguments in examples:
            validator.validate(arguments)
            if "action" in validator.schema.get("properties", {}):
                assert "action" in arguments, (name, arguments)
            if name == "manage_reminder":
                recipient_validator.validate(arguments)
        if name == "read_inbox":
            assert "/read_inbox" not in paths
            assert "reme_shell" not in text and "published_at" not in text
            continue
        definition = json.dumps([text, validator.schema], ensure_ascii=False)
        assert not re.search("inbox|收件箱", definition, re.I), name
        route = paths["/" + name]["post"]
        assert route["description"] == text
        if local:
            assert route["x-reme-expose"] is True
            bridge = TransferTool(name, tmp_path, description=route["description"], language=route["x-reme-language"])
            assert local.description == bridge.description
            assert text in local.description and str(tmp_path) in local.description
            assert ("请使用" if zh else "Use absolute") in local.description
            assert "description_zh" not in json.dumps(local.parameters)
            assert ("绝对路径" in local.parameters["properties"]["local_path"]["description"]) == zh
        else:
            tool = tools["reme_" + name]
            assert (tool.description, tool.parameters) == agent_tool_definition(job, {})
    assert ("完整" in jobs["traverse"].parameters["properties"]["path"]["oneOf"][1]["items"]["description"]) == zh
    async with app:
        result = await app.run_job("help")
        assert result.success and len(result.answer.splitlines()) == len(public)
        assert "=null" in result.answer and "=None" not in result.answer
        for hint in ("cmd:string*", "limit:integer=5", "无参数" if zh else "no args"):
            assert hint in result.answer and hint in jobs["help"].description
        for name in public:
            summary = " ".join(jobs[name].description.partition("\n\n")[0].splitlines())
            assert summary in result.answer
        assert "```" not in result.answer
        assert "reset_task" not in result.answer
        assert not argument_examples(result.answer)
        health = await app.run_job("health_check")
        version = await app.run_job("version")
        assert health.answer == "healthy"
        assert health.metadata["health"]["version"] == version.answer == version.metadata["version"]
        assert "index_ready" in health.metadata["health"]["components"]["keyword_index"]["default"]


@pytest.mark.asyncio
@pytest.mark.parametrize("language,read_only", [("zh", True), ("en", False)])
async def test_shell_prompt_example(make_app, tmp_path, language, read_only):
    directory = tmp_path / "workspace/project/mailer"
    directory.mkdir(parents=True)
    (directory / "tasks.md").write_text("Title\nTODO one\nTODO two\nTODO three\nTODO four\n")
    (directory / "done.md").write_text("DONE\n")
    async with make_app(language=language, components={"file_system": {"default": {"read_only": read_only}}}) as app:
        description = app.context.jobs["shell"].description
        assert "COMMAND --help" not in description
        for hint in ("python -c", "python3 - <<'PY'", "stat -c", "od -c", "2>&1", "$?"):
            assert hint in description
        for hint in (">>", "sed -i", "set -C"):
            assert (hint in description) is not read_only
        script = description.split("```sh\n")[1].split("\n```")[0]
        result = await app.run_job("shell", cmd=script)
        assert result.success, result.answer
        expected = ["remefs://project/mailer/tasks.md", "2:TODO one", "3:TODO two", "4:TODO three"]
        assert result.answer.splitlines() == expected
        assert "cat <<EOF" not in (await app.run_job("help")).answer
        (directory / "mon.md").write_text("timeout\nretry\nverified\n")
        for args in argument_examples(description):
            result = await app.run_job("shell", **args)
            assert result.success, result.answer
        assert (directory / "check.md").exists() is not read_only
        help_result = await app.run_job("shell", cmd="sed --help")
        assert help_result.success and ("-i" in help_result.answer) is not read_only
        tee = await app.run_job("shell", cmd="tee --help")
        assert tee.success and ("--append" in tee.answer) is not read_only


@pytest.mark.asyncio
@pytest.mark.parametrize("language,read_only", [("zh", True), ("en", False)])
async def test_python_prompt_example(make_app, tmp_path, language, read_only):
    directory = tmp_path / "workspace/project/mailer"
    directory.mkdir(parents=True)
    (directory / "mon.md").write_text("Title\nTODO trace\n")
    (directory / "tue.md").write_text("TODO retry\nTODO trace\n")
    (directory / "other.txt").write_text("TODO ignored\n")
    async with make_app(language=language, components={"file_system": {"default": {"read_only": read_only}}}) as app:
        description = app.context.jobs["python"].description
        methods = set(re.findall(r"reme\.(\w+)\(", description))
        assert {"grep", "rg", "cat", "stat"} <= methods <= PYTHON_COMMANDS
        assert ("tee" in methods) is not read_only
        assert 'reme.stat("-c", "%s", path)' in description
        assert "--expected-version" not in description and "exit_code" in description
        assert ".stdout" not in description and "hits.splitlines()" in description
        script = description.split("```python\n")[1].split("\n```")[0]
        result = await app.run_job("python", code=script)
        assert result.success, result.answer
        assert result.answer.splitlines() == [
            "TODO (2)",
            "2x trace",
            "  remefs://project/mailer/mon.md:2",
            "  remefs://project/mailer/tue.md:2",
            "1x retry",
            "  remefs://project/mailer/tue.md:1",
        ]
        assert "defaultdict" not in (await app.run_job("help")).answer
        outputs = ["Title", "1"]
        if not read_only:
            outputs.append("remefs://project/mailer/report.md")
        for args, expected in zip(argument_examples(description), outputs, strict=True):
            result = await app.run_job("python", **args)
            assert result.success, result.answer
            assert result.answer.strip() == expected
        assert (directory / "report.md").exists() is not read_only


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["zh", "en"])
async def test_patch_prompt_example(make_app, tmp_path, language):
    directory = tmp_path / "workspace/project/mailer"
    directory.mkdir(parents=True)
    note = directory / "mon.md"
    note.write_text("Mail 42 arrived twice after a timeout.\nTODO trace message 42\n")
    detail = directory / "retry.md"
    async with make_app(language=language) as app:
        description = app.context.jobs["apply_patch"].description
        assert "SUMMARY.md" not in description and "update_frontmatter" not in description
        assert ("覆盖" if language == "zh" else "overwrite") in description
        patch, move, delete = re.findall(r"```text\n(.*?)\n```", description, re.S)
        result = await app.run_job("apply_patch", patch=patch)
        assert result.success, result.answer
        assert note.read_text() == "Mail 42 arrived twice after a timeout.\nDONE trace message 42\n"
        assert detail.read_text() == "# Retry\nTODO test retry with the same message ID\n"
        assert (await app.run_job("apply_patch", patch=move)).success
        assert not detail.exists() and (directory / "retries.md").read_text().startswith("# Retries\n")
        draft = directory / "draft.md"
        draft.write_text("obsolete")
        assert (await app.run_job("apply_patch", patch=delete)).success
        assert not draft.exists()


@pytest.mark.asyncio
async def test_static_override_and_scoped_definition(make_app):
    app = make_app(
        "default",
        language="ZH_cn",
        components={"tag_index": {"default": {"tag_key": "topics"}}},
        jobs={
            "shell": {"description": "My shell", "description_zh": "我的终端"},
            "workflow": {"description": "Two steps", "steps": [{"backend": "version_step"}] * 2},
        },
    )
    async with app:
        jobs = app.context.jobs
        assert jobs["workflow"].description == "Two steps"
        assert jobs["shell"].description == "我的终端"
        assert "topics" not in jobs["update_frontmatter"].description
        agent = app.context.components["context_agent"]["auto-dream"]
        token = agent_tools.set(agent)
        try:
            for name in agent.job_tools:
                text, parameters = agent_tool_definition(jobs[name], {})
                assert re.search(r"[\u4e00-\u9fff]", text), name
                assert not re.search(r"^\[\w+\]|\{\w+\}", text, re.M)
                if name != "read_inbox":
                    definition = json.dumps([text, parameters], ensure_ascii=False)
                    assert not re.search("inbox|收件箱", definition, re.I), name
                for arguments in argument_examples(text):
                    Draft202012Validator(parameters).validate(arguments)
                if name in {"view_image", "list_frontmatter", "search", "list_tags", "traverse"}:
                    assert text == jobs[name].description
                if name == "view_image":
                    assert "reme_view_image" not in text
                    assert [args.get("detail") for args in argument_examples(text)] == [None, "original"]
                if name == "manage_reminder":
                    assert {ex["action"] for ex in argument_examples(text)} == {"list", "add", "cancel"}
                    assert "include_read_hours" in text and "mark_read" not in text
                    assert "mark_read" in jobs[name].description and "include_read_hours" not in jobs[name].description
                if name == "shell":
                    assert text == jobs[name].description
                    assert "expected_generation" not in parameters["properties"]
                if name == "python":
                    assert text == jobs[name].description
                    assert "reme.rg" in text and "reme.tee" in text
                if name == "read_inbox":
                    assert "reme_shell" in text and "reme_view_image" in text and "published_at" not in text
                    assert all(f"`{tool}`" in text for tool in ("read_inbox", "shell", "view_image"))
                    assert "reme_shell(" not in text and "reme_view_image(" not in text
                    fields = ("omitted_chars", "resource_path", "generation", "turn_id", "ranges")
                    assert all(key in text for key in fields)
                    assert argument_examples(text) == [{}]
                if name == "update_frontmatter":
                    assert text == jobs[name].description
                    assert "enum" not in parameters["properties"]["key"]
                    validator = Draft202012Validator(parameters)
                    for value in ("text", 2, False, [1, "b"], {"x": [None]}, None):
                        validator.validate({"path": "remefs://project/a.md", "key": "custom.field", "value": value})
        finally:
            agent_tools.reset(token)
        assert agent_tool_definition(jobs["shell"], {})[0] == "我的终端"
        assert "expected_generation" in jobs["shell"].parameters["properties"]


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["zh", "en"])
async def test_context_prompt_examples(make_app, language):
    async with make_app("default", language=language) as app:
        jobs = app.context.jobs
        job = jobs["manage_agent"]
        actions = argument_examples(job.description)
        assert {"action": "list"} in actions
        assert {args["action"] for args in actions} == set(job.parameters["properties"]["action"]["enum"])
        for args in actions:
            response = await app.run_job("manage_agent", **args)
            assert response.success, response.answer
            if args["action"] == "update_task":
                assert response.answer["task"] == args["task"]
            elif args["action"] == "reset_task":
                assert response.answer["source"] == "default"

        queries = argument_examples(jobs["list_context"].description)
        assert {"type": "plugin", "agent_name": "auto-finance"} in queries
        assert {"type": "project", "project_name": "mailer"} in queries
        for args in queries:
            response = await app.run_job("list_context", **args)
            assert response.success, response.answer
            if args.keys() <= {"page", "limit"}:
                assert set(response.answer) == {"global", "project", "session", "plugin"}
            else:
                assert set(response.answer) == {args.get("type", "session")}


def test_agent_actions_reject_ambiguous_arguments(make_app):
    parameters = make_app("default").context.jobs["manage_agent"].parameters
    validator = Draft202012Validator(parameters)
    assert set(parameters["properties"]) == {"action", "agent_name", "project_name", "task", "paths"}
    for invalid in (
        {"project_name": "mailer"},
        {"action": "disable"},
        {"action": "enable", "agent_name": "auto-project", "project_name": "mailer"},
        {"action": "get_task"},
        {"action": "get_task", "agent_name": "auto_memory", "project_name": "mailer"},
        {"action": "update_task", "project_name": "mailer", "task": " "},
        {"action": "reset_task", "project_name": "mailer", "task": "ignored"},
        {"action": "list_projects", "agent_name": "auto-project"},
        {"action": "bind", "project_name": "mailer", "path": "/work"},
        {"action": "replace", "project_name": "mailer", "paths": []},
        {"action": "unbind", "paths": ["/work"]},
    ):
        assert not validator.is_valid(invalid), invalid


def test_single_step_parameter_defaults_can_be_overridden(make_app):
    app = make_app(
        "default",
        language="en",
        jobs={"manage_agent": {"parameters": {"properties": {"task": {"description": "Custom task."}}}}},
    )
    parameters = app.context.jobs["manage_agent"].parameters
    assert parameters["properties"]["task"]["description"] == "Custom task."
    validator = Draft202012Validator(parameters)
    assert validator.is_valid({"action": "get_task", "agent_name": "auto_memory"})
    assert not validator.is_valid({"action": "update_task", "agent_name": "auto_memory"})


def test_read_only_and_description_fallback(make_app):
    app = make_app(language="fr", components={"file_system": {"default": {"read_only": True}}})
    for name in ("shell", "python"):
        assert "only read" in app.context.jobs[name].description
    assert "set -C" not in app.context.jobs["shell"].description
    assert "reme.tee" not in app.context.jobs["python"].description
    assert app.context.jobs["version"].description == app.config.jobs["version"].description


def test_schema_localization_preserves_data_and_property_names():
    value = {"description_zh": "data"}
    field = {"description": "Field", "description_zh": "字段", "const": value}
    schema = {"properties": {"description_zh": field}, "examples": [value]}
    zh = localized_schema(schema, "zh")
    assert zh["properties"]["description_zh"] == {"description": "字段", "const": value}
    assert zh["examples"] == [value]
    assert field["description"] == "Field"


@pytest.mark.asyncio
async def test_custom_language_suffix(make_app):
    app = make_app(
        language="XX_test",
        jobs={
            "shell": {
                "description_xx": "Custom shell",
                "parameters": {"properties": {"cmd": {"description_xx": "Custom command"}}},
            },
        },
    )
    job = app.context.jobs["shell"]
    assert job.language == "xx"
    assert job.description == "Custom shell"
    assert not any(key.startswith("description_") for key in job.kwargs)
    assert job.parameters["properties"]["cmd"]["description"] == "Custom command"
    assert "description_" not in json.dumps(job.parameters)
    assert app.config.jobs["shell"].parameters["properties"]["cmd"]["description_xx"] == "Custom command"
    service = create_service(app)
    service.build_service(app)
    service.add_jobs(app)
    assert service.api.openapi()["paths"]["/shell"]["post"]["description"] == job.description
    tools = {tool.name: tool for tool in await service.mcp_server.list_tools()}
    assert tools["reme_shell"].description == job.description
    assert tools["reme_shell"].parameters == job.parameters
    async with app:
        result = await app.run_job("help")
        assert result.success and job.description in result.answer
        assert "no args" in result.answer


def test_template_override_has_its_own_language_fallback():
    prompt = PromptHandler("zh-CN", task="Parent", task_zh="父类", hint_zh="提示")
    prompt.load_prompt_dict({"task": "Plugin task"})
    assert prompt.get_prompt("task") == "Plugin task"
    assert prompt.get_prompt("hint") == "提示"
    prompt.load_prompt_dict({"task_zh": "子类", "task": "Translated plugin task"})
    assert prompt.get_prompt("task") == "子类"
    assert prompt.render_template("{path} {memory_dir}", path="a/{memory_dir}", memory_dir="now") == (
        "a/{memory_dir} now"
    )


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_language_suffixes_and_fallback(tmp_path, monkeypatch, newline):
    prompt = PromptHandler("xx-test", title="Title", title_xx="Custom title", body="Body", body_xx=" ")
    assert prompt.get_prompt("title") == "Custom title"
    assert prompt.get_prompt("body") == "Body"
    monkeypatch.setattr("reme.utils.prompt.files", lambda package: tmp_path)
    header = newline.join([b"---", b"name: reme-cli", b"---", b""])
    for folder, text in [("reme-cli", b"Default"), ("reme-cli_xx", b"Custom skill")]:
        directory = tmp_path / "builtin" / "skills" / folder
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_bytes(header + text)
    assert prompt.load_skill("reme-cli") == header + b"Custom skill"
    assert PromptHandler("en-US").load_skill("reme-cli").endswith(b"Default")
    assert PromptHandler("xx/../reme-cli_xx").load_skill("reme-cli").endswith(b"Default")


@pytest.mark.parametrize("language, expected", [("xx-test", "Custom name"), ("zh", "Name"), ("", "Name")])
def test_nested_schema_translation(language, expected):
    field = {"description": "Name", "description_xx": "Custom name", "description_zh": ""}
    literal = {"description_xx": "data"}
    schema = {"$defs": {"name": {"anyOf": [{"items": field}, False]}}, "default": literal}
    result = localized_schema(schema, language)
    assert result["$defs"]["name"]["anyOf"] == [{"items": {"description": expected}}, False]
    assert result["default"] == literal
    assert field["description_xx"] == "Custom name"


def test_invalid_job_translation(make_app):
    with pytest.raises(ValueError, match="description_xx must be a string"):
        make_app(jobs={"version": {"description_xx": 123}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("enabled", False),
        ("expose", False),
        ("backend", "stream"),
        ("backend", "background"),
    ],
)
async def test_local_transfer_keeps_the_job_visibility_rules(make_app, tmp_path, field, value):
    from reme.components.agent.codex_app_server import BaseCodexAppServer
    from reme.services.mcp.tools import make_mcp_job_tool

    job = make_app().context.jobs["download"]
    tool = TransferTool(job.name, tmp_path, job=job)
    BaseCodexAppServer.validate_job_tools([tool])
    setattr(job, field, value)

    with pytest.raises((TypeError, ValueError), match="job_tools"):
        BaseCodexAppServer.validate_job_tools([tool])
    assert make_mcp_job_tool(tool, registered_names=set(), injected_job_kwargs={}, tool_error_on_failure=True) is None
    with patch("reme.components.client.transfer.transfer") as dispatch:
        result = await tool(local_path=str(tmp_path / "file"), remefs_path="remefs://global/file")
        assert not result.success and "unavailable" in result.answer
        dispatch.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("expose", [None, False, "false", "true", 1, True])
async def test_transfer_bridge_requires_explicit_expose_flag(tmp_path, expose):
    from fastmcp import FastMCP

    action = {"action": "download", "method": "POST", "x-reme-language": "en"}
    if expose is not None:
        action["x-reme-expose"] = expose
    with (
        patch("fastmcp.server.create_proxy", return_value=FastMCP("test")),
        patch.object(HttpClient, "list_actions", AsyncMock(return_value=[action])),
    ):
        async with local_mcp_server(transfer_dir=str(tmp_path)) as proxy:
            names = [tool.name for tool in await proxy.list_tools()]
            assert names == (["reme_download"] if expose is True else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("enabled", [False, True])
async def test_shell_help_tracks_nested_python_permission(make_app, language, enabled):
    async with make_app(
        language=language, service={"jobs": ["shell", "help"]}, jobs={"python": {"enabled": enabled}}
    ) as app:
        description = app.context.jobs["shell"].description
        help_result = await app.run_job("help", job="shell")
        assert help_result.success
        for text in (description, help_result.answer, agent_tool_definition(app.context.jobs["shell"], {})[0]):
            assert ("python -c" in text) is enabled
            assert ("python3" in text) is enabled
            assert "stat -c" in text
        for name in ("python", "python3"):
            result = await app.run_job("shell", cmd=f"{name} -c 'print(42)'")
            assert result.success is enabled, result.answer
