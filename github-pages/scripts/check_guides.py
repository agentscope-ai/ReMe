"""Compile the guide's runtime examples without starting services or reading users' workspaces."""

import ast
import re
import shlex
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from reme import ReMe
from reme.app.config import parse

SITE = Path(__file__).resolve().parents[1] / ".generated" / "site"


def check_plugin_imports(page):
    source = page.read_text(encoding="utf-8")
    for snippet in re.findall(r"^```python\n(.*?)^```", source, flags=re.MULTILINE | re.DOTALL):
        for node in ast.walk(ast.parse(snippet, filename=str(page))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.partition(".")[0] == "reme":
                module = import_module(node.module)
                for name in node.names:
                    assert hasattr(module, name.name), f"{page}: cannot import {name.name} from {node.module}"


def check(page, folder):
    source = page.read_text(encoding="utf-8")
    for snippet in re.findall(r"^```yaml\n(.*?)^```", source, flags=re.MULTILINE | re.DOTALL):
        settings = yaml.safe_load(snippet)
        if not isinstance(settings, dict):
            continue
        if not set(settings).intersection({"jobs", "components", "schedules", "extends", "service", "plugins"}):
            continue
        # A fragment in the command-limits guide extends the preceding file example.
        settings.setdefault("extends", "file_system")
        example = folder / page.with_suffix(".yaml").name
        example.write_text(yaml.safe_dump(settings), encoding="utf-8")
        ReMe.plan({"config": str(example)}, managed=True, launch=folder)

    for command in re.findall(r"^reme start .*$", source.replace("\\\n", ""), flags=re.MULTILINE):
        if ".yaml" not in command:
            ReMe.plan(parse(shlex.split(command)[2:], deployment=True), managed=True, launch=folder)


if __name__ == "__main__":
    with TemporaryDirectory() as workspace:
        for language in ("en", "zh"):
            for guide in sorted((SITE / language / "plugins").glob("*.md")):
                check_plugin_imports(guide)
            for guide in sorted((SITE / language).glob("*.md")):
                try:
                    check(guide, Path(workspace))
                except Exception as exc:
                    raise RuntimeError(f"Invalid configuration in {guide.relative_to(SITE)}") from exc
