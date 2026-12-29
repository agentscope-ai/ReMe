"""Check a minimal installation from outside the checkout, without pytest or optional SDKs."""

import sys
from importlib import metadata
from importlib.resources import files
from importlib.util import find_spec

import yaml
from packaging.requirements import Requirement

import reme
from reme_app import Application


def read_yaml(module: str, resource: str):
    return yaml.safe_load(files(module).joinpath(resource).read_text(encoding="utf-8"))


def check_wheel(version: str) -> None:
    package = metadata.distribution("reme-ai")
    assert package.version == version, (package.version, version)
    assert set(package.metadata.get_all("Provides-Extra")) == {"core", "dev"}
    (sandbox,) = (req for req in map(Requirement, package.requires) if req.name == "wasi-python")
    assert sandbox.marker and sandbox.marker.evaluate({"extra": "core"})
    assert not sandbox.marker.evaluate({"extra": "dev"})
    for name in ("agentscope", "asyncssh", "openai_codex", "claude_agent_sdk", "wasi_python"):
        assert find_spec(name) is None, name

    assert reme.__version__ == version
    assert not hasattr(reme, "Application")
    assert set(reme.__all__) == {"ReMe", "__version__"}
    assert vars(reme)["ReMe"] is reme.ReMe
    assert files("reme").joinpath("py.typed").is_file()
    assert not {"reme_engine", "fastapi", "fastmcp", "httpx", "uvicorn", "reme.plugins"} & sys.modules.keys()
    assert {e.name: e.value for e in package.entry_points if e.group == "console_scripts"} == {
        "reme": "reme.__main__:main"
    }
    assert {path.parts[0] for path in package.files if path.suffix == ".py"} == {"reme"}
    assert not any(path.parts[1] in {"schema", "enumeration"} for path in package.files if path.parts[0] == "reme")
    assert not any(str(p).startswith("reme/app/") for p in package.files)
    assert {p.name for p in package.files if str(p.parent) == "reme/core"} == {"__init__.py"}
    assert metadata.packages_distributions()["reme_app"] == ["reme-app"]
    assert Application.version == metadata.version("reme-app")
    framework = [req for req in map(Requirement, package.requires) if req.name == "reme-app"]
    pin = f"=={Application.version}"
    assert {str(req) for req in framework} == {f"reme-app{pin}", f'reme-app[agents]{pin}; extra == "core"'}
    assert files("reme_app").joinpath("py.typed").is_file()
    configs = files("reme_app").joinpath("builtin/config")
    assert {p.name for p in configs.iterdir() if p.name.endswith(".yaml")} == {"default.yaml", "managed.yaml"}
    assert not Application.plan({}).plugins.loaded
    assert not any(n.startswith("reme.plugins.") for n in sys.modules)
    entries = [e for e in package.entry_points if e.group == "reme.plugins"]
    manifests = {str(p.parent): p for p in package.files if p.name == "plugin.yaml"}
    assert {e.name for e in entries} == {"file-system", "context"}
    assert len(entries) == len(manifests) == 2
    for entry in entries:
        assert entry.value == "reme.plugins." + entry.name.replace("-", "_")
        root = entry.value.replace(".", "/")
        manifest = manifests[root]
        # Read the installed files without importing optional SDKs or activating any plugin.
        for module in yaml.safe_load(manifest.read_text(encoding="utf-8"))["backends"]:
            backend = manifest.parent / (module.replace(".", "/") + ".py")
            assert package.locate_file(backend).is_file(), backend

    import reme.plugins as plugins
    from reme.core import schema as host

    assert plugins.__all__ == []
    assert set(host.__all__) == {
        "BackendPath",
        "FileSystemError",
        "PathGrant",
        "PathRestrictions",
        "RemePath",
        "RemeUri",
        "TransferRequest",
        "ViewImageResult",
    }
    assert not any(name.startswith("reme.plugins.") for name in sys.modules)
    assert "reme_engine" not in sys.modules
    import reme_engine

    engine = reme_engine.engine_info()
    assert engine.package_version == metadata.version("reme-engine")
    assert metadata.packages_distributions()["reme_engine"] == ["reme-engine"]
    assert "search" in engine.supported_operations and "file_watching" in engine.supported_features
    assert hasattr(reme_engine, "RemeJsonlWatcher")

    builtin = files("reme").joinpath("builtin")
    assert builtin == package.locate_file("reme/builtin")
    presets = {p.stem for p in builtin.joinpath("config").iterdir() if p.suffix == ".yaml"}
    assert presets == {"default", "default_as", "default_cc"}, presets
    skills = ("reme-cli", "reme-fs-mcp", "reme-record")
    assert {entry.name for entry in builtin.joinpath("skills").iterdir() if entry.is_dir()} == {
        name + suffix for name in skills for suffix in ("", "_zh")
    }
    for name in skills:
        for suffix in ("", "_zh"):
            skill = builtin.joinpath("skills", name + suffix, "SKILL.md")
            header = yaml.safe_load(skill.read_text(encoding="utf-8").split("---", 2)[1])
            assert header["name"] == name and header["description"], skill
    assert (
        files("reme.plugins.file_system.components.index.keyword")
        .joinpath("stopwords.txt")
        .read_text(encoding="utf-8")
        .strip()
    )
    transfer = read_yaml("reme.plugins.file_system.transfer", "client.yaml")
    assert transfer["grant"] and transfer["grant_zh"]
    agents = "reme.plugins.context.components.agent"
    role = read_yaml(agents, "context.yaml")
    for key in ("system_prompt", "system_prompt_zh"):
        assert "`read_inbox`" in role[key]
    for backend in ("memory", "project", "dream"):
        task = read_yaml(agents, f"{backend}.yaml")
        for key in ("task", "task_zh"):
            assert "{memory_dir}" in task[key] and "`read_inbox`" not in task[key]
    prompts = read_yaml("reme_app.components.agent_wrapper", "base.yaml")
    assert prompts["base_system_prompt"] and prompts["base_system_prompt_zh"]

    from reme import ReMe, core
    from reme_app import BaseComponent, BaseStep

    assert core.application.ReMe is core.ReMe is ReMe
    assert issubclass(core.BaseComponent, BaseComponent)
    assert issubclass(core.BaseStep, BaseStep)
    assert core.ReMeConfig is ReMe.config_model
    assert core.StepSettings is core.BaseStep.settings_model
    assert ReMe.__module__ == "reme.core.application"

    for plugin in ("file-system", "context"):
        plan = ReMe.plan({"plugins": [plugin]})
        expected = ["file-system"] if plugin == "file-system" else ["file-system", "context"]
        assert "shell" in plan.config.jobs and list(plan.plugins.loaded) == expected, plugin
        assert {"manage_service", "watch_codex", "capture_screen"}.isdisjoint(plan.config.jobs)
    for name, sdk in (("default", "openai_codex"), ("default_as", "agentscope"), ("default_cc", "claude_agent_sdk")):
        try:
            ReMe.plan({"config": name})
        except ValueError as exc:
            assert sdk in str(exc), exc
        else:
            raise AssertionError(f"{name} should require {sdk}")

    from reme.plugins.file_system import schema as fs

    assert set(fs.__all__) == {
        "BackendMutationReceipt",
        "FileBlob",
        "FileFrontMatter",
        "FileLink",
        "FileNode",
        "FileStat",
        "LinkScopeEnum",
        "MutationReceipt",
        "MutationResult",
        "PatchRequest",
        "PythonRequest",
        "ShellRequest",
        "ShellResult",
        "StorageOperations",
        "TraverseGraph",
        "TraverseGraphEdge",
        "TraverseGraphNode",
        "UnsupportedEntry",
        "ViewImageRequest",
        "WriteCondition",
        "listed_child",
    }
    for module in (host, fs):
        assert all(hasattr(module, name) for name in module.__all__)
    assert {member.value for member in fs.LinkScopeEnum} == {"all", "real", "virtual"}
    assert "manage_service" in ReMe.plan({"plugins": ["file-system"]}, managed=True).config.jobs
    empty = ReMe.plan({"plugins": []})
    assert isinstance(empty.config.workspace, core.WorkspaceDirectories)
    assert set(empty.explain()["http"]) == {"version", "help", "health_check"}


if __name__ == "__main__":
    check_wheel(sys.argv[1])
