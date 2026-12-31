"""A single installed plugin can opt into two independent host namespaces."""

import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from reme_app import Application


class FirstHost(Application):
    app_name = "first"


class SecondHost(Application):
    app_name = "second"


@pytest.fixture
def installed_probe(tmp_path, monkeypatch):
    source = tmp_path / "source"
    package = source / "group_probe"
    steps = package / "steps"
    steps.mkdir(parents=True)
    (package / "__init__.py").touch()
    (steps / "__init__.py").touch()
    (steps / "probe.py").write_text(
        "from reme_app import BaseStep, register\n\n"
        '@register("probe")\n'
        "class Probe(BaseStep):\n"
        "    async def execute(self, ctx):\n"
        "        return ctx.app.app_name\n",
        encoding="utf-8",
    )
    (package / "plugin.yaml").write_text(
        """backends:
  - steps.probe
defaults:
  jobs:
    probe:
      steps:
        - backend: probe
""",
        encoding="utf-8",
    )
    (source / "pyproject.toml").write_text(
        """[project]
name = "group-probe"
version = "1.0"

[project.entry-points."first.plugins"]
group-probe = "group_probe"

[project.entry-points."second.plugins"]
group-probe = "group_probe"

[tool.setuptools.package-data]
group_probe = ["plugin.yaml"]
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, "-c", "from setuptools.build_meta import build_wheel; build_wheel('dist')"],
        cwd=source,
        check=True,
    )
    site = tmp_path / "site"
    with ZipFile(next((source / "dist").glob("*.whl"))) as wheel:
        wheel.extractall(site)
    monkeypatch.syspath_prepend(str(site))
    yield site
    for name in tuple(sys.modules):
        if name == "group_probe" or name.startswith("group_probe."):
            del sys.modules[name]


async def test_one_wheel_in_two_explicit_groups(installed_probe, tmp_path):
    for host in (FirstHost, SecondHost):
        assert not host.plan({}).plugins.loaded
    selection = {"plugins": ["group-probe"]}
    with pytest.raises(ValueError, match="unknown or reserved plugin"):
        Application.plan(selection)
    assert "group_probe" not in sys.modules

    for host in (FirstHost, SecondHost):
        async with host(launch=tmp_path / host.app_name, **selection) as app:
            assert (await app.call("probe")).answer == host.app_name
            assert app.plugins.loaded["group-probe"]["distribution"] == "group-probe"
    assert Path(sys.modules["group_probe"].__file__).is_relative_to(installed_probe)
