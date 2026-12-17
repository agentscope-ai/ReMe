"""Language selection and examples in the packaged ReMe skill."""

from types import SimpleNamespace

import pytest

from reme.components.agent.agent_wrapper import AsAgentWrapper, BaseAgentWrapper
from reme.core.context import ApplicationContext
from reme.utils.prompt import PromptHandler

# pylint: disable=missing-function-docstring,protected-access


def test_wrapper_rejects_dynamic_skills(tmp_path):
    wrapper = BaseAgentWrapper(app_context=ApplicationContext(workspace_dir=str(tmp_path)))
    with pytest.raises(TypeError, match="skills"):
        wrapper._merged_kwargs({"skills": ["run-task"]})


@pytest.mark.parametrize("name", ["unknown", "../reme", "/tmp/local", "record-skill_zh"])
def test_skill_names_cannot_select_paths_or_override_language(name):
    with pytest.raises(ValueError, match="Unknown built-in skill"):
        PromptHandler().load_skill(name)


@pytest.mark.asyncio
async def test_agentscope_preserves_role_and_native_toolkit_defaults(tmp_path, monkeypatch):
    from agentscope.tool import Toolkit

    from reme.components.agent.agent_wrapper.agentscope import (
        wrapper as agentscope_wrapper,
    )

    wrapper = AsAgentWrapper(as_llm="", app_context=ApplicationContext(workspace_dir=str(tmp_path)))
    wrapper.as_llm = SimpleNamespace(model=object())
    monkeypatch.setattr(wrapper, "_create_agent", SimpleNamespace)

    def toolkit(*, tools, mcps=()):
        return Toolkit(tools=tools, mcps=mcps)

    monkeypatch.setattr(agentscope_wrapper, "Toolkit", toolkit)
    options = wrapper._merged_kwargs({"system_prompt": "Role"})
    agent, _ = await wrapper._build_agent("execute", **options)
    assert agent.system_prompt.endswith("Role") and agent.system_prompt.count("# Using ReMe") == 1
    assert not await agent.toolkit._get_available_skills()


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["", "en", "fr", "zh", "zh-CN", "ZH_TW"])
async def test_backends_receive_the_same_packaged_instructions(tmp_path, monkeypatch, language):
    from datetime import datetime

    from reme.components.agent.agent_wrapper import CcAgentWrapper, CodexAgentWrapper
    from reme.components.agent.agent_wrapper import base as base_agent_wrapper

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 12, tzinfo=tz)

    monkeypatch.setattr(base_agent_wrapper, "datetime", Clock)
    ctx = ApplicationContext(workspace_dir=str(tmp_path), language=language)
    scope = AsAgentWrapper(as_llm="", app_context=ctx)
    scope.as_llm = SimpleNamespace(model=object())
    monkeypatch.setattr(scope, "_create_agent", SimpleNamespace)
    agent, _ = await scope._build_agent("hello")
    claude = CcAgentWrapper(app_context=ctx)._build_options("hello")
    codex = CodexAgentWrapper(app_context=ctx)
    thread = codex._thread_options(await codex._session_options({"native_tools": True}))
    assert claude.system_prompt == {"type": "custom", "prompt": agent.system_prompt, "snapshot": False}
    assert agent.system_prompt == thread["base_instructions"]
    chinese = language in {"zh", "zh-CN", "ZH_TW"}
    assert agent.system_prompt.count("# Using ReMe") == int(not chinese)
    assert agent.system_prompt.count("# 使用 ReMe") == int(chinese)
    assert "remefs://digest" in agent.system_prompt
    assert "## ReMe Skills" not in agent.system_prompt and "## ReMe 技能" not in agent.system_prompt
    assert not list(tmp_path.rglob("SKILL.md"))


@pytest.mark.parametrize("chinese", [True, False])
def test_workspace_skill_covers_default_jobs_and_validates_examples(chinese, monkeypatch):
    """Keep each published operation callable from the documented tool and CLI examples."""
    import io
    import json
    import re
    import shlex
    import sys

    from jsonschema import Draft202012Validator

    from reme.config import parse_args, resolve_app_config
    from reme.constants import FILE_TRANSFER_JOBS
    from reme.core.job_scope import tool_name
    from reme.schema.file_transfer import TransferRequest
    from reme.schema.python_execution import FILE_METHODS
    from reme.services.cli.stdin import fill_stdin

    skill = PromptHandler(language="zh" if chinese else "en").load_skill("reme")
    jobs = resolve_app_config(config="default", log_config=False)["jobs"]
    public = {
        name
        for name, job in jobs.items()
        if job.get("enabled", True)
        and job.get("enable_serve", True)
        and job.get("enable_tool", True)
        and job["backend"] == "base"
    }
    rows = re.findall(r"^\| `reme ([^`]+)` \| [^|]+ \|$", skill, re.MULTILINE)
    examples = []
    for command in rows:
        if " < " in command:
            assert command == "apply_patch < changes.patch"
            continue  # The heredoc below supplies the actual patch.
        examples.append(parse_args(*shlex.split(command)))
    # The same read command appears once as a compact MCP equivalent.
    assert "`reme_shell`" in skill
    assert json.loads(re.search(r'`(\{"cmd":.*?\})`', skill)[1]) == {"cmd": "cat remefs://daily/meeting.md"}
    # Capture the body of a quoted heredoc without executing any commands from the skill.
    commands = re.findall(r"^reme ([^\n]+?)(?: <<'(\w+)'\n([\s\S]*?)^\2)?$", skill, re.MULTILINE)
    for command, delimiter, body in commands:
        name, args = parse_args(*shlex.split(command))
        if delimiter:
            monkeypatch.setattr(sys, "stdin", io.StringIO(body))
            args = fill_stdin(name, args)
        examples.append((name, args))
    assert {name for name, _ in examples} == public
    for name, args in examples:
        assert name in public
        if name in FILE_TRANSFER_JOBS:
            TransferRequest.model_validate(args)
        else:
            Draft202012Validator(jobs[name]["parameters"]).validate(args)
    for name in jobs.keys() - public:
        assert f"`{name}`" in skill
        assert tool_name(name) not in skill and f"reme {name}" not in skill
    assert set(re.findall(r"^\| `reme\.(\w+)\(", skill, re.MULTILINE)) == FILE_METHODS
    assert "reme.command" not in skill
    for name in ("read", "write", "edit"):
        assert f"reme.{name}(" not in skill
        assert tool_name(name) not in skill and f"reme {name}" not in skill
    assert "data_base64" not in skill and "mcp__" not in skill


def test_step_templates_are_lazy_and_loaded_once(monkeypatch):
    from reme.steps.base_step import BaseStep

    loaded = []

    def load(handler, cls):
        loaded.append(cls)
        return handler.load_prompt_dict({"template": cls.__name__, "override": "base"})

    class Example(BaseStep):
        async def execute(self):
            pass

    monkeypatch.setattr(PromptHandler, "load_prompt_by_class", load)
    step = Example(prompt_dict={"override": "explicit"})
    assert not loaded
    assert step.get_prompt("template") == "Example"
    assert step.prompt_format("override") == "explicit"
    assert loaded.count(Example) == 1
