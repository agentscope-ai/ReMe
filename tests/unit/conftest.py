"""Keep shipped presets offline and isolated from local sessions."""

from functools import partial

import asyncssh
import pytest
from native_cases import storage_components

from reme import ReMe


@pytest.fixture
def make_app(tmp_path, monkeypatch):
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    monkeypatch.setenv("REME_OPENCLAW_AGENTS", str(tmp_path / "openclaw"))
    monkeypatch.setenv("REME_HERMES_HOME", str(tmp_path / "hermes"))

    def start(preset=None, *, workspace=None, **options):
        if preset is None:
            options.setdefault("plugins", ["file-system"])
        else:
            options["config"] = preset
        return ReMe(workspace={"root": str(tmp_path / "workspace"), **(workspace or {})}, **options)

    return start


@pytest.fixture(params=["local", "sqlite"])
def storage(request):
    """Exercise the same behavior on both built-in persistent stores."""
    return request.param


@pytest.fixture(params=["sftp"])
async def storage_workspace(make_app, tmp_path, request):
    """Return a restartable app and the project directory for file-backed stores."""
    if request.param == "local":
        yield make_app, tmp_path / "workspace/project"
        return
    if request.param == "sqlite":
        yield partial(make_app, components=storage_components("sqlite")), None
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
        settings = dict(
            host="test@127.0.0.1",
            path="/data",
            port=port,
            identity_file=str(identity),
            known_hosts=str(known),
        )
        components = {
            "storage": {"remote": {"backend": "sftp", "settings": settings}},
            "file_system": {"default": {"refs": {"storage": "remote"}}},
        }
        yield partial(make_app, components=components), root / "data/project"
