"""Workspace ownership across applications, processes, startup failures and exits."""

import asyncio
import sys

import pytest

from reme import Application


def application(path):
    return Application(workspace_dir=str(path), enable_logo=False, log_to_file=False)


@pytest.mark.asyncio
async def test_independent_workspaces_and_failed_start_release(tmp_path, monkeypatch):
    root = tmp_path / "one"
    app, other = application(root), application(tmp_path / "two" / ".." / "one")
    async with app, application(tmp_path / "two"):
        with pytest.raises(RuntimeError, match="already in use"):
            await other.start()
        assert (root / ".reme.lock").is_file()
    async with other:
        assert other.is_started
    bad = application(root)

    def fail(_components):
        raise ValueError("startup failure")

    with monkeypatch.context() as patch:
        patch.setattr("reme.core.application.topological_order", fail)
        with pytest.raises(ValueError, match="startup failure"):
            await bad.start()
    async with app:
        assert app.is_started


@pytest.mark.asyncio
async def test_writer_death_releases_workspace(tmp_path):
    code = """
import asyncio, sys
from reme import Application
async def hold():
    app = Application(workspace_dir=sys.argv[1],
                      enable_logo=False, log_to_console=False, log_to_file=False)
    async with app:
        print("locked", flush=True)
        await asyncio.Event().wait()
asyncio.run(hold())
"""
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", code, str(tmp_path), stdout=asyncio.subprocess.PIPE
    )
    try:
        assert (await asyncio.wait_for(proc.stdout.readline(), 60)).rstrip(b"\r\n") == b"locked"
        with pytest.raises(RuntimeError, match="already in use"):
            await application(tmp_path).start()
    finally:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
    async with application(tmp_path):
        pass
