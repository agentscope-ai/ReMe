"""The public service and scoped model tools share localized definitions."""

import json
import re

import pytest
from jsonschema import Draft202012Validator

from reme.components.client.transfer import TransferTool
from reme.components.context_agent.tools import ContextTools
from reme.core.job_scope import agent_tool_definition, agent_tools, visible_jobs
from reme.schema.python_execution import FILE_METHODS, READ_METHODS
from reme.services import create_service
from reme.utils.prompt import localized_schema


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
    public = set(visible_jobs(app.context, tools_only=True))
    assert len(public) == 18 and "list_notes" in public
    assert set(tools) == {"reme_" + name for name in public - {"upload", "download"}}
    recipient = tools["reme_manage_reminder"].parameters
    assert set(recipient["properties"]) == {"action", "status", "notice_id"}
    assert recipient["properties"]["action"]["enum"] == ["list", "mark_read"]
    assert "cancel" not in json.dumps(recipient["allOf"])
    for name in public | {"read_inbox"}:
        job = jobs[name]
        text = job.description
        assert text and bool(re.search(r"[\u4e00-\u9fff]", text)) == zh
        assert not re.search(r"^\[\w+\]|\{\w+\}", text, re.M)
        assert "description_zh" not in json.dumps(job.parameters)
        examples = argument_examples(text)
        if name not in {"apply_patch", "health_check", "help", "version"}:
            assert examples, name
        local = TransferTool(name, tmp_path, job=job) if name in {"upload", "download"} else None
        validator = Draft202012Validator(local.parameters if local else job.parameters)
        for arguments in examples:
            validator.validate(arguments)
        if name == "read_inbox":
            assert "/read_inbox" not in paths
            continue
        definition = json.dumps([text, validator.schema], ensure_ascii=False)
        assert not re.search("inbox|收件箱", definition, re.I), name
        route = paths["/" + name]["post"]
        assert route["description"] == text
        if local:
            bridge = TransferTool(name, tmp_path, description=route["description"], language=route["x-reme-language"])
            assert local.description == bridge.description
            assert text in local.description and str(tmp_path) in local.description
            assert "description_zh" not in json.dumps(local.parameters)
            assert ("绝对路径" in local.parameters["properties"]["local_path"]["description"]) == zh
        else:
            tool = tools["reme_" + name]
            assert (tool.description, tool.parameters) == agent_tool_definition(job, {})
    assert ("完整" in jobs["traverse"].parameters["properties"]["path"]["oneOf"][1]["items"]["description"]) == zh
    async with app:
        result = await app.run_job("help")
        assert result.success and len(result.answer.splitlines()) == len(public)
        for name in public:
            summary = " ".join(jobs[name].description.partition("\n\n")[0].splitlines())
            assert summary in result.answer
        assert "```" not in result.answer
        assert "reset_task" not in result.answer
        assert not argument_examples(result.answer)


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("read_only", [True, False])
async def test_shell_prompt_example(make_app, tmp_path, language, read_only):
    directory = tmp_path / "workspace/project/mailer"
    directory.mkdir(parents=True)
    (directory / "tasks.md").write_text("Title\nTODO one\nTODO two\nTODO three\nTODO four\n")
    (directory / "done.md").write_text("DONE\n")
    async with make_app(language=language, components={"file_system": {"default": {"read_only": read_only}}}) as app:
        description = app.context.jobs["shell"].description
        for hint in (">>", "sed -i", "tee --create-only", "python -c"):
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


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("read_only", [True, False])
async def test_python_prompt_example(make_app, tmp_path, language, read_only):
    directory = tmp_path / "workspace/project/mailer"
    directory.mkdir(parents=True)
    (directory / "mon.md").write_text("Title\nTODO trace\n")
    (directory / "tue.md").write_text("TODO retry\nTODO trace\n")
    (directory / "other.txt").write_text("TODO ignored\n")
    async with make_app(language=language, components={"file_system": {"default": {"read_only": read_only}}}) as app:
        description = app.context.jobs["python"].description
        methods = set(re.findall(r"reme\.(\w+)\(", description))
        assert methods == (READ_METHODS if read_only else FILE_METHODS)
        assert ("in_place=True" in description) is not read_only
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
        for args in argument_examples(description):
            result = await app.run_job("python", **args)
            assert result.success, result.answer
        assert (directory / "report.md").exists() is not read_only


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["zh", "en"])
async def test_patch_prompt_example(make_app, tmp_path, language):
    directory = tmp_path / "workspace/project/mailer"
    directory.mkdir(parents=True)
    note = directory / "mon.md"
    note.write_text("Mail 42 arrived twice after a timeout.\nTODO trace message 42\n")
    detail = directory / "retry.md"
    detail.write_text("Old draft\n")
    async with make_app(language=language) as app:
        description = app.context.jobs["apply_patch"].description
        assert "OVERVIEW.md" not in description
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
        scope = ContextTools(agent)
        token = agent_tools.set(scope)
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
                if name in {"view_image", "list_notes", "search", "list_tags", "traverse"}:
                    assert text == jobs[name].description
                if name == "view_image":
                    assert "reme_view_image" not in text
                    assert [args.get("detail", "high") for args in argument_examples(text)] == ["high", "original"]
                if name == "manage_reminder":
                    assert {ex["action"] for ex in argument_examples(text)} == {"list", "add", "cancel"}
                    assert "dedup_key" in text and "mark_read" not in text
                    assert "mark_read" in jobs[name].description and "dedup_key" not in jobs[name].description
                if name == "shell":
                    assert "只读" in text and "expected_generation" not in parameters["properties"]
                if name == "python":
                    assert "只读" in text
                    assert "reme.view_image" not in text and "reme.tee" not in text
                if name == "read_inbox":
                    assert "reme_shell" in text and "reme_view_image" in text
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
        actions = argument_examples(jobs["manage_agent"].description)
        assert {args["action"] for args in actions} == set(
            jobs["manage_agent"].parameters["properties"]["action"]["enum"]
        )
        for args in actions:
            response = await app.run_job("manage_agent", **args)
            assert response.success, response.answer
            if args["action"] == "update_task":
                assert response.answer["task"] == args["task"]
            elif args["action"] == "reset_task":
                assert response.answer["source"] == "default"

        queries = argument_examples(jobs["list_context"].description)
        assert {"project_name": "mailer"} in queries
        assert {"type": "project", "project_name": "mailer"} in queries
        for args in queries:
            response = await app.run_job("list_context", **args)
            assert response.success, response.answer
            if args:
                assert set(response.answer) == {args.get("type", "session")}


def test_read_only_and_description_fallback(make_app):
    app = make_app(language="fr", components={"file_system": {"default": {"read_only": True}}})
    assert "Read-only" in app.context.jobs["shell"].description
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
