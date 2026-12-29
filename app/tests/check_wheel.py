"""Check the standalone wheel from a clean environment outside the repository."""

import asyncio
import sys
from importlib.metadata import distribution
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path

from reme_app import Application, RuntimePlan, __version__


async def check():
    package = distribution("reme-app")
    assert package.version == __version__
    if len(sys.argv) == 2:
        assert sys.argv[1] == f"app-v{__version__}"
    # A stale build directory can package a removed subpackage alongside its replacement module.
    root = Path(__file__).resolve().parents[1] / "src"
    expected = {"reme_app/" + path.relative_to(root).as_posix() for path in root.rglob("*.py")}
    installed = {path.as_posix() for path in package.files if path.suffix == ".py"}
    assert installed == expected, sorted(installed ^ expected)
    assert not package.entry_points
    for name in ("reme", "reme_engine", "flowllm", "openai_codex", "agentscope", "claude_agent_sdk"):
        assert find_spec(name) is None, name
    for path in (
        "py.typed",
        "core/agent_sessions.py",
        "core/agent_tools.py",
        "builtin/config/default.yaml",
        "components/agent_wrapper/base.yaml",
        "builtin/config/managed.yaml",
    ):
        assert files("reme_app").joinpath(path).is_file(), path
    from reme_app.services.http import HttpService

    assert HttpService.__module__ == "reme_app.services.http"
    assert not any(str(p).startswith("reme_app/builtin/") and p.suffix == ".py" for p in package.files)
    plan = Application.plan({}, managed=True)
    assert not plan.plugins.loaded
    assert "manage_service" in RuntimePlan.restore(Application, plan.payload).config.jobs
    async with Application() as app:
        assert (await app.call("version")).answer == package.version


if __name__ == "__main__":
    asyncio.run(check())
