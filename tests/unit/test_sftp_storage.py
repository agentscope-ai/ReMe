"""SFTP operations against an isolated loopback server with no shell access."""

import json
import os

import asyncssh
import pytest
import pytest_asyncio


@pytest_asyncio.fixture
async def sftp_app(make_app, tmp_path):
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
        async with make_app(components=components) as app:
            yield app, root / "data/project"


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_sftp_directory_moves_invalidate_nested_versions(sftp_app, cached):
    app, project = sftp_app
    root = "remefs://project"
    path = f"{root}/work/nested/note.md"

    async def shell(cmd):
        result = await app.run_job("shell", cmd=cmd)
        assert result.success, result.answer
        return result.answer

    for name, body in (("work", "OLD"), ("next", "NEW"), ("other", "REF")):
        note = project / name / "nested/note.md"
        note.parent.mkdir(parents=True)
        if cached:
            await shell(f"echo {body} > {root}/{name}/nested/note.md")
        else:
            note.write_bytes(f"{body}\n".encode())
        # SFTP v3 reports only whole seconds. Make the metadata collision deterministic.
        os.utime(note, (1700000000, 1700000000))

    other = f"{root}/other/nested/note.md"
    incoming = f"{root}/next/nested/note.md"
    unchanged = json.loads(await shell(f"stat {other}"))["version"]
    moved = json.loads(await shell(f"stat {incoming}"))["version"]
    old = json.loads(await shell(f"stat {path}"))["version"]
    await shell(f"mv {root}/work {root}/prev")
    await shell(f"mv {root}/next {root}/work")
    rejected = await app.run_job("shell", cmd=f"echo stale | tee --expected-version '{old}' {path}")
    assert not rejected.success
    assert rejected.metadata["reme_shell"]["error"]["code"] == "file_conflict"
    assert not rejected.metadata["reme_shell"]["changed_paths"]
    assert await shell(f"cat {path}") == "NEW\n"
    assert await shell(f"cat {root}/prev/nested/note.md") == "OLD\n"
    # Reuse the source name without a second ReMe rename or write to change its revision.
    replacement = project / "next/nested/note.md"
    replacement.parent.mkdir(parents=True)
    replacement.write_bytes(b"ALT\n")
    os.utime(replacement, (1700000000, 1700000000))
    assert json.loads(await shell(f"stat {incoming}"))["version"] != moved
    current = json.loads(await shell(f"stat {path}"))["version"]
    assert current != old
    await shell(f"echo fresh | tee --expected-version '{current}' {path}")
    await shell(f"echo valid | tee --expected-version '{unchanged}' {other}")
