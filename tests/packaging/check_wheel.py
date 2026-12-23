"""Check a minimal installation from outside the checkout, without pytest or optional SDKs."""

import sys
from importlib import metadata
from importlib.resources import files
from importlib.util import find_spec

import reme_engine
import yaml

from reme.config import resolve_app_config
from reme.config.prepare import prepare_context


def check_wheel(version: str) -> None:
    package = metadata.distribution("reme-ai")
    assert package.version == version, (package.version, version)
    assert set(package.metadata.get_all("Provides-Extra")) == {"core", "dev"}
    for name in ("agentscope", "asyncssh", "openai_codex", "claude_agent_sdk"):
        assert find_spec(name) is None, name

    engine = reme_engine.engine_info()
    assert engine.package_version == metadata.version("reme-engine")
    assert metadata.packages_distributions()["reme_engine"] == ["reme-engine"]
    assert "search" in engine.supported_operations and "file_watching" in engine.supported_features
    assert hasattr(reme_engine, "RemeJsonlWatcher")

    builtin = files("reme").joinpath("builtin")
    assert builtin == package.locate_file("reme/builtin")
    skills = ("reme-cli", "reme-fs-mcp", "reme-record")
    assert {entry.name for entry in builtin.joinpath("skills").iterdir() if entry.is_dir()} == {
        name + suffix for name in skills for suffix in ("", "_zh")
    }
    for name in skills:
        for suffix in ("", "_zh"):
            skill = builtin.joinpath("skills", name + suffix, "SKILL.md")
            header = yaml.safe_load(skill.read_text(encoding="utf-8").split("---", 2)[1])
            assert header["name"] == name and header["description"], skill
    assert files("reme.components.index.keyword").joinpath("stopwords.txt").read_text(encoding="utf-8").strip()
    for package, resource, key in (
        ("reme.components.client", "transfer.yaml", "grant"),
        ("reme.steps.system", "help.yaml", "no_args"),
    ):
        prompts = yaml.safe_load(files(package).joinpath(resource).read_text(encoding="utf-8"))
        assert prompts[key] and prompts[f"{key}_zh"]
    agents = files("reme.components.context_agent")
    role = yaml.safe_load(agents.joinpath("base.yaml").read_text(encoding="utf-8"))
    for key in ("system_prompt", "system_prompt_zh"):
        assert "reme_read_inbox()" in role[key]
    for backend in ("memory", "project", "dream", "plugin"):
        task = yaml.safe_load(agents.joinpath(f"{backend}.yaml").read_text(encoding="utf-8"))
        for key in ("task", "task_zh"):
            assert "{memory_dir}" in task[key] and "reme_read_inbox()" not in task[key]
    wrapper = files("reme.components.agent.agent_wrapper")
    prompts = yaml.safe_load(wrapper.joinpath("base.yaml").read_text(encoding="utf-8"))
    assert prompts["base_system_prompt"] and prompts["base_system_prompt_zh"]

    for name in ("file_system", "default", "default_as", "default_cc", "connector"):
        jobs = resolve_app_config(config=name, log_config=False)["jobs"]
        assert "shell" in jobs and "restart_service" not in jobs, name
        if name in {"default", "default_as", "default_cc"}:
            assert "run_auto_memory" in jobs
        if name == "connector":
            assert jobs["capture_screen"]["enabled"] is False
    managed = prepare_context({}, managed=True)
    assert managed.app_config.jobs["restart_service"].exposure == "internal"


if __name__ == "__main__":
    check_wheel(sys.argv[1])
