"""Keep shipped presets offline and isolated from local sessions."""

from functools import partial
from importlib.metadata import distribution

import asyncssh
import pytest
from native_cases import storage_components

from reme import ReMe
from reme.app.plugin import read_manifest


@pytest.fixture(scope="session")
def plugin_names():
    """Resolve test overrides from the shipped manifests, including in wheel tests."""
    names = {}
    for entry in distribution("reme-ai").entry_points.select(group="reme.plugins"):
        defaults = read_manifest(entry).get("defaults", {})
        groups = {**defaults.get("components", {}), "jobs": defaults.get("jobs", {})}
        for kind, entries in groups.items():
            for key in entries:
                assert (kind, key) not in names, f"Ambiguous test override: {kind}.{key}"
                names[kind, key] = f"{entry.name}.{key}"
    return names


def binding(kind, name, values):
    data = dict(values)
    item = {"backend": data.pop("backend")} if "backend" in data else {}
    refs = {}
    if kind == "context_agent":
        refs["inbox"] = name
    for key in (
        "agent_wrapper",
        "skill_catalog",
        "personal_agent_id",
        "storage",
        "file_system",
        "store",
        "connector",
        "context_agent",
    ):
        if key in data:
            refs["personal" if key == "personal_agent_id" else key] = data.pop(key)
    if kind == "step" and name == "manage_project":
        refs["agent"] = "auto-project"
    if refs:
        item["refs"] = refs
    if data:
        item["settings"] = data
    return item


@pytest.fixture
def make_app(tmp_path, monkeypatch, plugin_names):
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    monkeypatch.setenv("REME_OPENCLAW_AGENTS", str(tmp_path / "openclaw"))
    monkeypatch.setenv("REME_HERMES_HOME", str(tmp_path / "hermes"))

    def start(preset="file_system", **options):
        groups = {}
        for kind, entries in options.pop("components", {}).items():
            groups[kind] = {
                plugin_names.get((kind, key), key): binding(kind, key, value) for key, value in entries.items()
            }
        jobs = {}
        for key, settings in options.pop("jobs", {}).items():
            job = dict(settings)
            if "steps" in job:
                job["steps"] = [binding("step", key, step) for step in job["steps"]]
            jobs[plugin_names.get(("jobs", key), key)] = job
        settings = {
            k: options.pop(k)
            for k in list(options)
            if k.endswith("_dir") or k in {"timezone", "environment", "allowed_paths"}
        }
        if "test-review" in options.get("plugins", []):
            options["plugins"] = ["auto-memory", "auto-dream", "auto-project", *options["plugins"]]
        if "language" in options:
            options["language"] = options["language"].split("-")[0]
        return ReMe(
            config=preset,
            workspace={"root": str(tmp_path / "workspace"), "resource_dir": settings.pop("resource_dir", "resource")},
            app=settings,
            components=groups,
            jobs=jobs,
            **options,
        )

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
