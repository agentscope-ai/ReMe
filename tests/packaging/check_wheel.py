"""Check a minimal installation from outside the checkout, without pytest or optional SDKs."""

import sys
from importlib import metadata
from importlib.resources import files
from importlib.util import find_spec

import yaml

import reme
from reme.app import Application


def read_yaml(module: str, resource: str):
    return yaml.safe_load(files(module).joinpath(resource).read_text(encoding="utf-8"))


def check_wheel(version: str) -> None:
    package = metadata.distribution("reme-ai")
    assert package.version == version, (package.version, version)
    assert set(package.metadata.get_all("Provides-Extra")) == {"core", "dev", "python"}
    for name in ("agentscope", "asyncssh", "openai_codex", "claude_agent_sdk"):
        assert find_spec(name) is None, name

    assert reme.__version__ == version
    assert not hasattr(reme, "Application")
    assert "reme.application" not in sys.modules
    assert files("reme").joinpath("py.typed").is_file()
    assert files("reme").joinpath("__init__.pyi").is_file()
    assert files("reme").joinpath("app/services/__init__.pyi").is_file()
    assert files("reme").joinpath("plugins/context_agent/agent_wrapper/__init__.pyi").is_file()
    assert not any(path.parts[0] == "app" for path in package.files)
    configs = files("reme.app").joinpath("builtin/config")
    assert {p.name for p in configs.iterdir() if p.name.endswith(".yaml")} == {"default.yaml", "managed.yaml"}
    assert files("reme.app").joinpath("py.typed").is_file()
    assert not Application.plan({}).plugins.loaded
    assert not any(n.startswith("reme.plugins.") for n in sys.modules)
    entries = [e for e in package.entry_points if e.group == "reme.plugins"]
    assert len(entries) == 8
    for entry in entries:
        assert package.locate_file(entry.module.replace(".", "/") + "/plugin.yaml").is_file()

    assert "reme_engine" not in sys.modules
    import reme_engine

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
    assert files("reme.plugins.file_system.index.keyword").joinpath("stopwords.txt").read_text(encoding="utf-8").strip()
    transfer = read_yaml("reme.plugins.file_system.client", "transfer.yaml")
    assert transfer["grant"] and transfer["grant_zh"]
    role = read_yaml("reme.plugins.context_agent", "base.yaml")
    for key in ("system_prompt", "system_prompt_zh"):
        assert "`read_inbox`" in role[key]
    for backend in ("memory", "project", "dream"):
        task = read_yaml(f"reme.plugins.auto_{backend}", "agent.yaml")
        for key in ("task", "task_zh"):
            assert "{memory_dir}" in task[key] and "`read_inbox`" not in task[key]
    prompts = read_yaml("reme.plugins.context_agent.agent_wrapper", "base.yaml")
    assert prompts["base_system_prompt"] and prompts["base_system_prompt_zh"]

    from reme import ReMe

    for name, count in (("file_system", 1), ("connector", 3)):
        plan = ReMe.plan({"config": name})
        assert "shell" in plan.config.jobs and len(plan.plugins.loaded) == count, name
        assert "manage_service" not in plan.config.jobs
        if name == "connector":
            assert "connector-screenshot" in plan.plugins.loaded
    assert "manage_service" in ReMe.plan({"config": "file_system"}, managed=True).config.jobs
    empty = ReMe.plan({"plugins": []})
    assert set(empty.explain()["http"]) == {"version", "help", "health_check"}


if __name__ == "__main__":
    check_wheel(sys.argv[1])
