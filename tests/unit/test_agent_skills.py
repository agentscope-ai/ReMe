"""Workspace skill references and their model-facing catalog."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from reme.components.agent.agent_wrapper import AsAgentWrapper, BaseAgentWrapper
from reme.core.context import ApplicationContext

# pylint: disable=missing-function-docstring,protected-access

SKILL = {"name": "run-task", "description": "Run this task", "path": "reme_agents/Remy/skills/run-task/SKILL.md"}


@pytest.mark.parametrize(
    "value",
    [
        None,
        "all",
        ["run-task"],
        [{"name": "run-task"}],
        [{**SKILL, "content": "Inline body"}],
        [{**SKILL, "description": "  "}],
        [{**SKILL, "name": "../other"}],
        [{**SKILL, "path": "../other/SKILL.md"}],
        [{**SKILL, "path": "/other/SKILL.md"}],
        [{**SKILL, "path": "C:/other/SKILL.md"}],
        [{**SKILL, "path": "reme_agents/Remy/README.md"}],
    ],
)
def test_reject_invalid_skill_reference(tmp_path, value):
    wrapper = BaseAgentWrapper(app_context=ApplicationContext(workspace_dir=str(tmp_path)))
    with pytest.raises(ValidationError):
        wrapper.set_skills(value)


@pytest.mark.parametrize("language,heading", [("en", "## ReMe Skills"), ("zh", "## ReMe 技能")])
def test_catalog_overrides_and_file_validation(tmp_path, language, heading):
    wrapper = BaseAgentWrapper(app_context=ApplicationContext(workspace_dir=str(tmp_path), language=language))
    wrapper.set_system_prompt("Role").set_skills([SKILL])
    assert wrapper._merged_kwargs({"skills": []}) == {"system_prompt": "Role"}
    with pytest.raises(FileNotFoundError):
        wrapper._merged_kwargs({})
    manifest = tmp_path / SKILL["path"]
    manifest.parent.mkdir(parents=True)
    manifest.write_text("Private body")
    for _ in range(2):
        merged = wrapper._merged_kwargs({})
        assert "skills" not in merged
        prompt = merged["system_prompt"]
        assert prompt.startswith("Role") and prompt.count(heading) == 1
        assert str(tmp_path) in prompt and SKILL["path"] in prompt and SKILL["description"] in prompt
        assert "Private body" not in prompt
    with pytest.raises(ValueError, match="Duplicate"):
        wrapper._merged_kwargs({"skills": [SKILL, SKILL]})
    manifest.rename(manifest.with_name("original"))
    manifest.symlink_to(manifest.with_name("original"))
    with pytest.raises(ValueError, match="symlink"):
        wrapper._merged_kwargs({})


@pytest.mark.asyncio
async def test_agentscope_exposes_reme_file_through_role_and_uses_native_toolkit_defaults(tmp_path, monkeypatch):
    from agentscope.tool import Toolkit

    from reme.components.agent.agent_wrapper.agentscope import (
        wrapper as agentscope_wrapper,
    )

    wrapper = AsAgentWrapper(as_llm="", app_context=ApplicationContext(workspace_dir=str(tmp_path)))
    wrapper.as_llm = SimpleNamespace(model=object())
    manifest = tmp_path / SKILL["path"]
    manifest.parent.mkdir(parents=True)
    manifest.write_text("Private body")
    monkeypatch.setattr(wrapper, "_create_agent", SimpleNamespace)

    def toolkit(*, tools, mcps=()):
        return Toolkit(tools=tools, mcps=mcps)

    monkeypatch.setattr(agentscope_wrapper, "Toolkit", toolkit)
    options = wrapper._merged_kwargs({"skills": [SKILL], "system_prompt": "Role"})
    agent, _ = await wrapper._build_agent("execute", **options)
    assert (
        "Role" in agent.system_prompt and "# Using ReMe" in agent.system_prompt and SKILL["path"] in agent.system_prompt
    )
    assert SKILL["name"] not in await agent.toolkit._get_available_skills()


@pytest.mark.asyncio
@pytest.mark.parametrize(("language", "heading"), [("en", "# Using ReMe"), ("zh-CN", "# 使用 ReMe")])
async def test_backends_receive_the_same_packaged_instructions(tmp_path, monkeypatch, language, heading):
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
    thread = codex._thread_options(codex._reply_kwargs({"native_tools": True}))
    assert claude.system_prompt == {"type": "custom", "prompt": agent.system_prompt, "snapshot": False}
    assert agent.system_prompt == thread["base_instructions"]
    assert agent.system_prompt.count(heading) == 1 and "remefs://digest" in agent.system_prompt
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

    from reme.components.agent.agent_wrapper.skills import reme_skill
    from reme.config import parse_args, resolve_app_config
    from reme.constants import FILE_TRANSFER_JOBS
    from reme.core.job_scope import tool_name
    from reme.schema.file_transfer import TransferRequest
    from reme.schema.python_execution import FILE_METHODS
    from reme.services.cli.stdin import fill_stdin

    skill = reme_skill(chinese)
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
