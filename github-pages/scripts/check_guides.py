"""Compile the guide's runtime examples without starting services or reading users' workspaces."""

import ast
import re
import shlex
import tomllib
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from reme_app.config.yaml_loader import load_mapping
from reme_app.core import Caller
from reme_app.services.cli import parse, split_call

from reme import ReMe
from reme.core.schema import TransferRequest

PACKAGES = {"reme", "reme_app", "reme_engine"}
SITE = Path(__file__).resolve().parents[1] / ".generated" / "site"


def check_imports(page, source):
    for snippet in re.findall(r"^```python\n(.*?)^```", source, flags=re.MULTILINE | re.DOTALL):
        for node in ast.walk(ast.parse(snippet, filename=str(page))):
            if isinstance(node, ast.Import):
                for name in node.names:
                    if name.name.partition(".")[0] in PACKAGES:
                        import_module(name.name)
            if not isinstance(node, ast.ImportFrom) or not node.module or node.level:
                continue
            if node.module.partition(".")[0] not in PACKAGES:
                continue
            module = import_module(node.module)
            for name in node.names:
                assert hasattr(module, name.name), f"{page}: cannot import {name.name} from {node.module}"


def check_plugin_packages(source):
    """A flat package list must include the subpackages referenced by its manifest."""
    for snippet in re.findall(r"^```toml\n(.*?)^```", source, flags=re.MULTILINE | re.DOTALL):
        project = tomllib.loads(snippet)
        packages = project.get("tool", {}).get("setuptools", {}).get("packages")
        if not isinstance(packages, list):
            continue
        entries = project["project"]["entry-points"]["reme.plugins"]
        for block in re.findall(r"^```yaml\n(.*?)^```", source, flags=re.MULTILINE | re.DOTALL):
            for module in load_mapping(block).get("backends", ()):
                for root in entries.values():
                    package = f"{root}.{module}".rpartition(".")[0]
                    assert package in packages, f"Missing {package} in tool.setuptools.packages"


def check_calls(source, app, *, tutorial=False):
    """Validate documented requests without running shell code, file transfers or Jobs."""
    for block in re.findall(r"^```bash\b[^\n]*\n(.*?)^```", source, flags=re.MULTILINE | re.DOTALL):
        for line in re.findall(r"^reme (.+)$", block.replace("\\\n", ""), flags=re.MULTILINE):
            name, *args = shlex.split(line)
            if name in {"config", "daemon", "plugin", "start"}:
                continue
            target = app
            if name == "run":
                # The local CLI compiles its own plan before resolving the Job.
                config, name, params = split_call([a for a in args if a not in {"--json", "--stream"}], "Job")
                if tutorial and (
                    config.get("config") in {"status.yaml", "mail.yaml"} or config.get("plugins") == ["auto-mail"]
                ):
                    # These Jobs depend on mail plugins built by the reader.
                    continue
                plan = ReMe.plan(config, launch=app.paths.launch)
                target = ReMe(runtime_plan=plan, lazy_components=True)
            else:
                if tutorial and name == "mail_status":
                    continue
                params = parse([arg for arg in args if re.match(r"^[\w.-]+=", arg)])
            job = target.job_manager.get_visible(name, Caller(protocol="cli"))
            assert job is not None, f"Unavailable Job: {name}"
            if any(arg.startswith("<") for arg in args):
                field = target.stdin_field(name, params)
                assert field, f"Unexpected stdin for {name}"
                params[field] = "sample input"
            if name in {"upload", "download"}:
                TransferRequest.model_validate(params)
            else:
                job.parse(params)


def check(page, folder, app):
    source = page.read_text(encoding="utf-8")
    check_imports(page, source)
    if page.name in {"memory_files.md", "memory_search.md", "tags.md"}:
        # The field written by update_frontmatter differs from the search filter named tags.
        tag_key = app.loaded_component("tag_index", "default").settings.tag_key
        keys = re.findall(r"\bkey=(\w+)", source)
        assert tag_key in keys, f"{page}: expected key={tag_key}"
        if page.name == "tags.md":
            assert set(keys) == {tag_key}, f"{page}: incorrect tag field in {keys}"
    tutorial = page.parent.name == "plugins"
    check_calls(source, app, tutorial=tutorial)
    if tutorial:
        # The examples use plugins readers build locally, outside the site environment.
        check_plugin_packages(source)
        return
    for snippet in re.findall(r"^```yaml\n(.*?)^```", source, flags=re.MULTILINE | re.DOTALL):
        settings = load_mapping(snippet)
        if not set(settings).intersection({"jobs", "components", "schedules", "extends", "service", "plugins"}):
            continue
        # Partial file examples use the same plugin as the preceding setup.
        if "plugins" not in settings and "extends" not in settings:
            settings["plugins"] = ["file-system"]
        example = folder / page.with_suffix(".yaml").name
        example.write_text(yaml.safe_dump(settings), encoding="utf-8")
        ReMe.plan({"config": str(example)}, managed=True, launch=folder)

    for command in re.findall(r"^reme start(?: .*)?$", source.replace("\\\n", ""), flags=re.MULTILINE):
        if ".yaml" not in command:
            ReMe.plan(parse(shlex.split(command)[2:]), managed=True, launch=folder)


if __name__ == "__main__":
    with TemporaryDirectory() as workspace:
        app = ReMe(config="default", launch=workspace, workspace={"root": workspace})
        for language in ("en", "zh"):
            for guide in sorted((SITE / language).rglob("*.md")):
                try:
                    check(guide, Path(workspace), app)
                except Exception as exc:
                    raise RuntimeError(f"Invalid configuration in {guide.relative_to(SITE)}") from exc
