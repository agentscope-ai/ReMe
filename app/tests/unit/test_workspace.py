"""Resolve resources and per-instance state from a shared workspace."""

import pytest
from pydantic import ValidationError
from reme_app import Application
from reme_app.daemon.supervisor import Supervisor


def test_resource_dir_is_relative_to_workspace(tmp_path):
    assert Application(workspace={"root": str(tmp_path)}).paths.resource == tmp_path / "resource"
    config = {"workspace": {"root": str(tmp_path), "resource_dir": "data/feeds"}}
    for paths in (
        Application(workspace=config["workspace"]).paths,
        Supervisor(Application, config).paths,
    ):
        assert paths.resource == tmp_path / "data/feeds"
        assert paths.daemon == tmp_path / "daemon" / paths.instance
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("value", ["", "..", ".", "path/../../outside", "/tmp/absolute"])
def test_invalid_resource_dir(value):
    with pytest.raises(ValidationError, match="resource_dir"):
        Application(workspace={"resource_dir": value})


def test_shared_workspace(tmp_path, monkeypatch):
    def service(port, **cfg):
        return Application(workspace={"root": str(tmp_path), **cfg}, service={"port": port}).paths

    monkeypatch.setattr("socket.gethostname", lambda: "worker45")
    paths = service(1025)
    assert paths.daemon == tmp_path / "daemon/application-worker45"
    assert paths.logs == tmp_path / "logs/application-worker45"
    assert paths.socket == service(1024).socket
    monkeypatch.setattr("socket.gethostname", lambda: "worker69")
    other = service(1025)
    assert paths.workspace == other.workspace
    assert paths.socket != other.socket
    assert service(1025, instance="alpha", state_root=str(tmp_path / "local")).daemon == tmp_path / "local/daemon/alpha"


@pytest.mark.parametrize("field", ["root", "state_root"])
@pytest.mark.parametrize("value", ["", "  ", "bad\x00path"])
def test_invalid_explicit_root_does_not_select_default_workspace(field, value):
    with pytest.raises(ValidationError, match=field):
        Application.plan({"workspace": {field: value}})
