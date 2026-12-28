"""The CLI owns dotenv loading, independently of SDK imports and calls."""

import os

import pytest

from reme.app import Application, FlowError
from reme.app.config.environment import LaunchEnvironment
from reme.app.services.cli import cli


def test_launch_directory_priority_and_snapshot(tmp_path, monkeypatch):
    cwd = tmp_path / "project" / "child"
    cwd.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("DEMO_ORIGIN", "shell")
    monkeypatch.delenv("DEMO_NEW", raising=False)
    (tmp_path / ".env").write_text("DEMO_NEW=ancestor\n")
    selected = cwd / ".env"
    selected.write_text("DEMO_ORIGIN=file\nexport DEMO_NEW='a=b # text' # note\n")
    origin = LaunchEnvironment()
    assert origin.resolve()["DEMO_ORIGIN"] == "shell"
    assert origin.resolve()["DEMO_NEW"] == "a=b # text"
    override = cwd / "private.env"
    override.write_text("DEMO_ORIGIN=override # note\n")
    with LaunchEnvironment(override).applied():
        assert os.getenv("DEMO_ORIGIN") == "override"
        assert os.getenv("DEMO_NEW") == "a=b # text"
    assert os.environ["DEMO_ORIGIN"] == "shell"
    assert "DEMO_NEW" not in os.environ
    selected.write_text("DEMO_NEW=changed\n")
    assert LaunchEnvironment().resolve()["DEMO_NEW"] == "changed"
    selected.unlink()
    assert origin.resolve()["DEMO_NEW"] == "a=b # text"


def test_search_depth_and_new_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("DEMO_NEW=ancestor\n")
    cwd = tmp_path / "a/b/c/d/e/f"
    cwd.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    monkeypatch.delenv("DEMO_NEW", raising=False)
    source = LaunchEnvironment()
    assert "DEMO_NEW" not in source.resolve()
    (cwd / ".env").write_text("DEMO_NEW=child\n")
    assert LaunchEnvironment().resolve()["DEMO_NEW"] == "child"
    (cwd / ".env").unlink()
    monkeypatch.chdir(cwd.parent)
    assert "DEMO_NEW" not in LaunchEnvironment().resolve()


@pytest.mark.parametrize("bad", ["BAD KEY=secret", "KEY= 'secret", "KEY=secret\0", "secret"])
def test_invalid_file_hides_values(tmp_path, monkeypatch, bad):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("# comment\n" + bad)
    with pytest.raises(FlowError, match="line 2") as err:
        LaunchEnvironment().resolve()
    assert "secret" not in str(err.value)
    assert err.value.code == "invalid_config"


async def test_explicit_file_is_required_and_sdk_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEMO_NEW", raising=False)
    (tmp_path / ".env").write_text("DEMO_NEW=from-file\n")
    async with Application() as app:
        assert (await app.call("version")).success
        assert "DEMO_NEW" not in os.environ
    with pytest.raises(FlowError, match="Missing environment file"):
        await cli(Application, ["run", "version", "--env-file", "missing.env"])
