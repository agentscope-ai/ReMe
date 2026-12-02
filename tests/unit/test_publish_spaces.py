"""The same release payload updates both providers without touching user-owned data."""

import json
import subprocess
from types import SimpleNamespace
from zipfile import ZipFile

import httpx
import pytest

from deploy import publish


def build_bundle(output, version, revision):
    """Supply stand-in wheel bytes for file ownership and release transport tests."""
    for package in ("reme_ai", "reme_studio"):
        (output.parent / f"{package}-{version}-py3-none-any.whl").write_bytes(package.encode())
    publish.build(version, revision, output, output.parent)


def test_bundle_reproducible_and_verified(tmp_path):
    """Build the same archive twice and reject a changed payload."""
    one, two = tmp_path / "one.zip", tmp_path / "two.zip"
    for output in (one, two):
        build_bundle(output, "1.2.3", "a" * 40)
    assert one.read_bytes() == two.read_bytes()
    files = publish.read_bundle(one)
    assert b".whl" not in files["requirements.txt"]
    assert "reme_ai-1.2.3-py3-none-any.whl" in files
    with ZipFile(two, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, b"changed" if name == "app.py" else data)
    with pytest.raises(ValueError, match="checksum"):
        publish.read_bundle(two)


def test_preview_upgrade_from_original_bundle(tmp_path):
    """Old release manifests remain readable, and an upgrade adds both preview assets."""
    new, old = tmp_path / "new.zip", tmp_path / "old.zip"
    build_bundle(new, "1.2.3", "a" * 40)
    files = publish.read_bundle(new)
    manifest = json.loads(files[publish.MANIFEST])
    del manifest["format"]
    for name in publish.PREVIEW_FILES:
        del manifest["files"][name]
    with ZipFile(old, "w") as archive:
        for name in manifest["files"]:
            archive.writestr(name, files[name])
        archive.writestr(publish.MANIFEST, json.dumps(manifest))

    repo = tmp_path / "space"
    repo.mkdir()
    publish.update_files(repo, publish.read_bundle(old))
    image = repo / "studio-preview.jpg"
    image.write_bytes(b"custom preview")
    with pytest.raises(ValueError, match="local change to studio-preview.jpg"):
        publish.update_files(repo, files)
    assert image.read_bytes() == b"custom preview"
    image.unlink()
    publish.update_files(repo, files)
    assert image.read_bytes() == files["studio-preview.jpg"]
    assert (repo / "preview.css").read_bytes() == files["preview.css"]


def test_conflict_checked_before_install(tmp_path):
    """Report conflicts without partially replacing the local template."""
    bundle = tmp_path / "release.zip"
    build_bundle(bundle, "1.0.0", "a" * 40)
    repo = tmp_path / "repo"
    repo.mkdir()
    publish.update_files(repo, publish.read_bundle(bundle))
    (repo / "reme.yaml").write_text("custom")
    build_bundle(bundle, "1.0.1", "b" * 40)
    before = {p.name: p.read_bytes() for p in repo.iterdir()}
    with pytest.raises(ValueError, match="reme.yaml"):
        publish.update_files(repo, publish.read_bundle(bundle))
    assert before == {p.name: p.read_bytes() for p in repo.iterdir()}
    (repo / "reme.yaml").write_bytes((publish.TEMPLATE / "reme.yaml").read_bytes())
    (repo / "notes.md").write_text("private")
    publish.update_files(repo, publish.read_bundle(bundle))
    assert not (repo / "reme_ai-1.0.0-py3-none-any.whl").exists()
    assert (repo / "reme_ai-1.0.1-py3-none-any.whl").is_file()
    assert (repo / "notes.md").read_text() == "private"


def test_publish_retry_reconciles_same_commit(tmp_path):
    """Resume after a successful push and a failed deployment request."""
    bare, seed = tmp_path / "remote", tmp_path / "seed"

    def run(*args, cwd=tmp_path):
        subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True)

    run("init", "--bare", "--initial-branch=main", str(bare))
    run("clone", str(bare), str(seed))
    (seed / "README.md").write_text("new Space")
    run("add", "README.md", cwd=seed)
    run("-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-m", "Initial", cwd=seed)
    run("push", "origin", "main", cwd=seed)
    count = []
    provider = SimpleNamespace(OFFICIAL="org/template", prepare=lambda *a, **kw: (str(bare), "main"))

    def start(*_args, changed, **_options):
        count.append(changed)
        if len(count) == 1:
            raise RuntimeError("temporary deployment failure")

    provider.start = start
    provider.ready = lambda *a: len(count) == 2
    path = tmp_path / "release.zip"
    build_bundle(path, "1.2.3", "a" * 40)
    with pytest.raises(ValueError, match="Duplicate"):
        publish.publish(provider, "me/copy", "local-test", path)
    with pytest.raises(RuntimeError, match="temporary"):
        publish.publish(provider, "me/copy", "local-test", path, public=True)
    publish.publish(provider, "me/copy", "local-test", path)
    publish.publish(provider, "me/copy", "local-test", path)
    assert count == [True, False]


def test_modelscope_free_hardware_and_runtime_proof(monkeypatch):
    """Check a stopped Studio's SDK settings, free allocation and newly booted release."""
    provider = publish.modelscope
    info = {"sdk_type": "gradio", "sdk_version": "6.29.1", "visibility": "public", "hardware": "platform/2v-cpu-8g-mem"}
    fingerprint = "a" * 64
    logs = [f"ReMe Space ready 30 {fingerprint}"]
    calls = []

    def request(method, path, _token, **kwargs):
        calls.append((method, path, kwargs))
        if path.startswith("/hardware"):
            return {"hardware": [{"name": info["hardware"], "resource_type": "free"}]}
        if path.endswith("/logs/run"):
            return {"logs": logs}
        return info

    monkeypatch.setattr(provider, "request", request)
    name = "AgentScope/ReMe"
    assert provider.OFFICIAL == name
    assert provider.prepare(name, "test", public=True, sdk="6.29.1")[1] == "master"
    provider.start(name, "test", changed=False, sdk="6.29.1")
    assert calls[-1][:2] == ("POST", f"/{name}/deploy")
    info.update(status="Running", host="https://example.ms.show")
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, text="previous image"))
    assert not provider.ready(name, "test", "revision", fingerprint, 25)
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, text=fingerprint))
    assert provider.ready(name, "test", "revision", fingerprint, 25)
    with pytest.raises(ValueError, match="private"):
        provider.prepare(name, "test", public=False, sdk="6.29.1")
    info["visibility"] = "private"
    assert provider.ready(name, "test", "revision", fingerprint, 25)
    assert not provider.ready(name, "test", "revision", fingerprint, 31)
    logs.append(f"ReMe Space ready 35 {'b' * 64}")
    assert not provider.ready(name, "test", "revision", fingerprint, 25)
