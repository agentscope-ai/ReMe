"""Keep shipped presets offline and isolated from local sessions."""

from copy import deepcopy
from functools import lru_cache, partial
from types import SimpleNamespace

import asyncssh
import pytest
import pytest_asyncio
import yaml

from reme import Application
from reme.config import loader

_parse_yaml = lru_cache(maxsize=8)(yaml.safe_load)


def _load_yaml(stream):
    return deepcopy(_parse_yaml(stream.read()))


@pytest.fixture
def make_app(tmp_path, monkeypatch):
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    monkeypatch.setenv("REME_OPENCLAW_AGENTS", str(tmp_path / "openclaw"))
    monkeypatch.setenv("REME_HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("REME_SERVICE_INFO", "")

    def start(preset="file_system", **options):
        # Only reuse parsing of identical YAML. Expand the current environment and apply overrides on fresh data.
        with monkeypatch.context() as patch:
            patch.setattr(loader, "yaml", SimpleNamespace(safe_load=_load_yaml))
            config = loader.resolve_app_config(
                config=preset, workspace_dir=str(tmp_path / "workspace"), log_config=False, log_to_file=False, **options
            )
        app = Application(**config)
        app.context.schedule_cron = False
        return app

    return start


@pytest_asyncio.fixture(params=["sftp"])
async def storage_workspace(make_app, tmp_path, request):
    """Start fresh applications against the same local or loopback SFTP files."""
    if request.param == "local":
        yield make_app, tmp_path / "workspace/project"
        return
    assert request.param == "sftp"

    root = tmp_path / "remote"
    (root / "data").mkdir(parents=True)
    host = asyncssh.generate_private_key("ssh-ed25519")
    client = asyncssh.generate_private_key("ssh-ed25519")
    identity = tmp_path / "client"
    identity.write_bytes(client.export_private_key())
    identity.chmod(0o600)
    known = tmp_path / "known_hosts"
    async with asyncssh.listen(
        "127.0.0.1",
        0,
        server_host_keys=[host],
        authorized_client_keys=asyncssh.import_authorized_keys(client.export_public_key().decode()),
        sftp_factory=lambda channel: asyncssh.SFTPServer(channel, chroot=str(root)),
    ) as server:
        port = server.get_port()
        known.write_bytes(f"[127.0.0.1]:{port} ".encode() + host.export_public_key())
        remote = dict(
            backend="sftp",
            host="test@127.0.0.1",
            path="/data",
            port=port,
            identity_file=str(identity),
            known_hosts=str(known),
        )
        components = {"storage": {"remote": remote}, "file_system": {"default": {"storage": "remote"}}}
        yield partial(make_app, components=components), root / "data/project"
