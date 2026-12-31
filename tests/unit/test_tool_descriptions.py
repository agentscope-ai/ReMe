"""Ensure the SDK, CLI and HTTP tools describe the same localized requests."""

import json
import re

import pytest
from jsonschema import Draft202012Validator
from native_cases import bound_tool, invoke
from reme_app.core import Caller
from reme_app.jobs.job import localized
from reme_app.services.mcp import make_tool
from reme_app.utils import PromptHandler

from reme.core.workspace import load_skill
from reme.plugins.file_system.components.file_system.shell.registry import (
    PYTHON_COMMANDS,
)


def argument_examples(description):
    return [json.loads(raw) for raw in re.findall(r"`({[^`\n]*})`", description)]


@pytest.mark.parametrize("language", ["zh", "en"])
async def test_public_tool_descriptions(make_app, language):
    caller = Caller(protocol="mcp")
    async with make_app("default", language=language) as app:
        public = app.job_manager.public(caller)
        assert {"shell", "manage_agent", "manage_project", "reminder_inbox"} <= public.keys()
        assert not {"read_inbox", "reminder_outbox", "run_auto_memory"}.intersection(public)
        assert not {"upload", "download"}.intersection(public)
        assert {"upload", "download"} <= app.job_manager.public(Caller(protocol="http")).keys()
        assert set(app.runtime_plan.explain()["mcp"]) == set(app.runtime_plan.mcp_tools.values())
        assert set(public) == set(app.runtime_plan.mcp_tools)
        for name, job in public.items():
            tool = make_tool(app, caller, job, name)
            assert tool.description == job.description
            assert tool.parameters == job.schema()
            Draft202012Validator.check_schema(tool.parameters)
            if name == "shell":
                fields = tool.parameters["properties"]
                assert set(fields) == {"cmd", "execution_timeout"}
                assert ("直接传入" in fields["cmd"]["description"]) == (language == "zh")
            if name in {"list_context", "list_frontmatter", "traverse", "search", "reminder_inbox"}:
                for example in argument_examples(tool.description):
                    Draft202012Validator(tool.parameters).validate(example)
            result = await app.call("help", name=name)
            assert result.success and result.answer["name"] == name
            assert result.answer["full_name"] == job.full_name


@pytest.mark.parametrize("language,read_only", [("zh", True), ("en", False)])
async def test_shell_prompt_example(make_app, tmp_path, language, read_only):
    directory = tmp_path / "workspace/project/mailer"
    directory.mkdir(parents=True)
    (directory / "tasks.md").write_text("Title\nTODO one\nTODO two\nTODO three\nTODO four\n")
    (directory / "done.md").write_text("DONE\n")
    async with make_app(
        language=language, components={"file_system": {"default": {"settings": {"read_only": read_only}}}}
    ) as app:
        description = app.job_manager.jobs["shell"].description
        assert "COMMAND --help" not in description
        for hint in ("python -c", "python3 - <<'PY'", "stat -c", "od -c", "2>&1", "$?"):
            assert hint in description
        for hint in (">>", "sed -i", "set -C", "mv --update=none-fail"):
            assert (hint in description) is not read_only
        script = description.split("```sh\n")[1].split("\n```")[0]
        result = await invoke(app, "shell", cmd=script)
        assert result.success, result.answer
        expected = ["remefs://project/mailer/tasks.md", "2:TODO one", "3:TODO two", "4:TODO three"]
        assert result.answer.splitlines() == expected
        assert "cat <<EOF" not in (await invoke(app, "help")).answer
        (directory / "mon.md").write_text("timeout\nretry\nverified\n")
        for args in argument_examples(description):
            result = await invoke(app, "shell", **args)
            assert result.success, result.answer
        assert (directory / "check.md").exists() is not read_only
        help_result = await invoke(app, "shell", cmd="sed --help")
        assert help_result.success and ("-i" in help_result.answer) is not read_only
        tee = await invoke(app, "shell", cmd="tee --help")
        assert tee.success and ("--append" in tee.answer) is not read_only


@pytest.mark.parametrize("language,read_only", [("zh", True), ("en", False)])
async def test_python_prompt_example(make_app, tmp_path, language, read_only):
    directory = tmp_path / "workspace/project/mailer"
    directory.mkdir(parents=True)
    (directory / "mon.md").write_text("Title\nTODO trace\n")
    (directory / "tue.md").write_text("TODO retry\nTODO trace\n")
    (directory / "other.txt").write_text("TODO ignored\n")
    async with make_app(
        language=language, components={"file_system": {"default": {"settings": {"read_only": read_only}}}}
    ) as app:
        description = app.job_manager.jobs["python"].description
        methods = set(re.findall(r"reme\.(\w+)\(", description))
        assert {"grep", "rg", "cat", "stat"} <= methods <= PYTHON_COMMANDS
        assert ("tee" in methods) is not read_only
        assert 'reme.stat("-c", "%s", path)' in description
        assert "--expected-version" not in description and "exit_code" in description
        assert ".stdout" not in description and "hits.splitlines()" in description
        script = description.split("```python\n")[1].split("\n```")[0]
        result = await invoke(app, "python", code=script)
        assert result.success, result.answer
        assert result.answer.splitlines() == [
            "TODO (2)",
            "2x trace",
            "  remefs://project/mailer/mon.md:2",
            "  remefs://project/mailer/tue.md:2",
            "1x retry",
            "  remefs://project/mailer/tue.md:1",
        ]
        assert "defaultdict" not in (await invoke(app, "help")).answer
        outputs = ["Title", "1"]
        if not read_only:
            outputs.append("remefs://project/mailer/report.md")
        for args, expected in zip(argument_examples(description), outputs, strict=True):
            result = await invoke(app, "python", **args)
            assert result.success, result.answer
            assert result.answer.strip() == expected
        assert (directory / "report.md").exists() is not read_only


@pytest.mark.parametrize("language", ["zh", "en"])
async def test_patch_prompt_example(make_app, tmp_path, language):
    directory = tmp_path / "workspace/project/mailer"
    directory.mkdir(parents=True)
    note = directory / "mon.md"
    note.write_text("Mail 42 arrived twice after a timeout.\nTODO trace message 42\n")
    detail = directory / "retry.md"
    async with make_app(language=language) as app:
        description = app.job_manager.jobs["apply_patch"].description
        assert "SUMMARY.md" not in description and "update_frontmatter" not in description
        assert "mv --update=none-fail" in description
        assert ("拒绝覆盖" if language == "zh" else "refuses to overwrite") in description
        patch, move, delete = re.findall(r"```text\n(.*?)\n```", description, re.S)
        result = await invoke(app, "apply_patch", patch=patch)
        assert result.success, result.answer
        assert note.read_text() == "Mail 42 arrived twice after a timeout.\nDONE trace message 42\n"
        assert detail.read_text() == "# Retry\nTODO test retry with the same message ID\n"
        assert (await invoke(app, "apply_patch", patch=move)).success
        assert not detail.exists() and (directory / "retries.md").read_text().startswith("# Retries\n")
        draft = directory / "draft.md"
        draft.write_text("obsolete")
        assert (await invoke(app, "apply_patch", patch=delete)).success
        assert not draft.exists()


@pytest.mark.parametrize("language", ["zh", "en"])
async def test_context_prompt_examples(make_app, language):
    async with make_app("default", language=language) as app:
        jobs = app.job_manager.jobs
        queries = argument_examples(jobs["list_context"].description)
        assert {"type": "plugin", "agent_name": "auto-finance"} in queries
        assert {"type": "project", "project_name": "mailer"} in queries
        for args in queries:
            response = await invoke(app, "list_context", **args)
            assert response.success, response.answer
            if args.keys() <= {"page", "limit"}:
                assert set(response.answer) == {"global", "project", "session", "plugin"}
            else:
                assert set(response.answer) == {args.get("type", "session")}


def test_agent_actions_reject_ambiguous_arguments(make_app):
    parameters = make_app("default").job_manager.jobs["manage_agent"].schema()
    validator = Draft202012Validator(parameters)
    assert set(parameters["properties"]) == {"action", "agent_name", "task"}
    for invalid in (
        {"project_name": "mailer"},
        {"action": "disable"},
        {"action": "enable", "agent_name": "auto_project", "project_name": "mailer"},
        {"action": "get_task"},
        {"action": "get_task", "agent_name": "auto_memory", "project_name": "mailer"},
        {"action": "update_task", "project_name": "mailer", "task": " "},
        {"action": "reset_task", "project_name": "mailer", "task": "ignored"},
        {"action": "list_projects", "agent_name": "auto_project"},
        {"action": "bind", "project_name": "mailer", "path": "/work"},
        {"action": "replace", "project_name": "mailer", "paths": []},
        {"action": "unbind", "paths": ["/work"]},
    ):
        assert not validator.is_valid(invalid), invalid


def test_shell_prompt_keeps_literal_parameter_expansion(make_app, monkeypatch):
    monkeypatch.setenv("n", "private-shell-setting")
    app = make_app("default")
    description = app.job_manager.jobs["shell"].description
    assert "${n:-0}" in description
    assert "private-shell-setting" not in description


def test_job_descriptions_can_be_overridden_but_the_input_model_owns_parameters(make_app):
    app = make_app(jobs={"shell": {"description": "Configured shell."}})
    assert app.job_manager.jobs["shell"].description == "Configured shell."
    with pytest.raises(ValueError, match="parameters"):
        make_app(jobs={"shell": {"parameters": {}}})


def test_read_only_and_description_fallback(make_app):
    app = make_app(language="en", components={"file_system": {"default": {"settings": {"read_only": True}}}})
    for name in ("shell", "python"):
        assert "only read" in app.job_manager.jobs[name].description
    assert "set -C" not in app.job_manager.jobs["shell"].description
    assert "reme.tee" not in app.job_manager.jobs["python"].description
    assert app.job_manager.jobs["version"].description == app.config.jobs["version"].description


def test_schema_localization_preserves_data_and_property_names():
    value = {"description_zh": "data"}
    field = {"description": "Field", "description_zh": "字段", "const": value}
    schema = {"properties": {"description_zh": field}, "examples": [value]}
    zh = localized(schema, "zh")
    assert zh["properties"]["description_zh"] == {"description": "字段", "const": value}
    assert zh["examples"] == [value]
    assert field["description"] == "Field"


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
    monkeypatch.setattr("reme.core.workspace.skills.files", lambda package: tmp_path)
    header = newline.join([b"---", b"name: reme-cli", b"---", b""])
    for folder, text in [("reme-cli", b"Default"), ("reme-cli_xx", b"Custom skill")]:
        directory = tmp_path / "builtin" / "skills" / folder
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_bytes(header + text)
    assert load_skill("reme-cli", prompt.language) == header + b"Custom skill"
    assert load_skill("reme-cli", "en-US").endswith(b"Default")
    assert load_skill("reme-cli", "xx/../reme-cli_xx").endswith(b"Default")


@pytest.mark.parametrize("language, expected", [("xx-test", "Custom name"), ("zh", "Name"), ("", "Name")])
def test_nested_schema_translation(language, expected):
    field = {"description": "Name", "description_xx": "Custom name", "description_zh": ""}
    literal = {"description_xx": "data"}
    schema = {"$defs": {"name": {"anyOf": [{"items": field}, False]}}, "default": literal}
    result = localized(schema, language)
    assert result["$defs"]["name"]["anyOf"] == [{"items": {"description": expected}}, False]
    assert result["default"] == literal
    assert field["description_xx"] == "Custom name"


@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("enabled", [False, True])
async def test_shell_help_tracks_nested_python_permission(make_app, language, enabled):
    async with make_app(language=language, jobs={"python": {"enabled": enabled}}) as app:
        description = app.job_manager.jobs["shell"].description
        help_result = await invoke(app, "help", name="shell")
        assert help_result.success
        with bound_tool(app, "shell") as tool:
            for text in (description, help_result.answer["description"], tool.description):
                assert ("python -c" in text) is enabled
                assert ("python3" in text) is enabled
                assert "stat -c" in text
        for name in ("python", "python3"):
            result = await invoke(app, "shell", cmd=f"{name} -c 'print(42)'")
            assert result.success is enabled, result.answer
