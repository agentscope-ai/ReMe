"""Each platform release updates its managed files without touching user-owned data."""

import subprocess
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import httpx
import pytest

from deploy.modelscope import publish


def build_bundle(output, version, revision):
    """Supply stand-in wheel bytes for file ownership and release transport tests."""
    (output.parent / f"reme_ai-{version}-py3-none-any.whl").write_bytes(b"reme")
    with ZipFile(output.parent / f"reme_studio-{version}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(ZipInfo("reme_studio/static/space-preview.html"), b"<html><!--space-setup--></html>")
    publish.build(version, revision, output, output.parent)


def test_bundle_reproducible_and_verified(tmp_path):
    """The platform archive has a deterministic digest and rejects foreign manifests."""
    one, two = tmp_path / "one.zip", tmp_path / "two.zip"
    for output in (one, two):
        build_bundle(output, "1.2.3", "a" * 40)
    assert one.read_bytes() == two.read_bytes()
    with ZipFile(one) as archive:
        assert all(entry.external_attr >> 16 == 0o100644 for entry in archive.infolist())
    files = publish.read_bundle(one)
    assert "reme_ai-1.2.3-py3-none-any.whl" in files
    assert "workspace_snapshots.py" in files
    foreign = tmp_path / "foreign.zip"
    with ZipFile(foreign, "w") as archive:
        for name, data in files.items():
            if name == publish.MANIFEST:
                data = data.replace(publish.PLATFORM.encode(), b"other-platform")
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="release bundle"):
        publish.read_bundle(foreign)
    with ZipFile(two, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, b"changed" if name == "app.py" else data)
    with pytest.raises(ValueError, match="checksum"):
        publish.read_bundle(two)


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
    (repo / "reme.yaml").write_bytes((publish.ROOT / "reme.yaml").read_bytes())
    (repo / "notes.md").write_text("private")
    publish.update_files(repo, publish.read_bundle(bundle))
    assert not (repo / "reme_ai-1.0.0-py3-none-any.whl").exists()
    assert (repo / "reme_ai-1.0.1-py3-none-any.whl").is_file()
    assert (repo / "notes.md").read_text() == "private"


def test_publish_retry_reconciles_same_commit(tmp_path, monkeypatch):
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
    monkeypatch.setattr(publish, "provider", provider)
    path = tmp_path / "release.zip"
    build_bundle(path, "1.2.3", "a" * 40)
    with pytest.raises(ValueError, match="Duplicate"):
        publish.publish("me/copy", "local-test", path)
    with pytest.raises(RuntimeError, match="temporary"):
        publish.publish("me/copy", "local-test", path, public=True)
    publish.publish("me/copy", "local-test", path)
    publish.publish("me/copy", "local-test", path)
    assert count == [True, False]


def test_modelscope_free_hardware_and_runtime_proof(monkeypatch):
    """Check a stopped Studio's SDK settings, free allocation and newly booted release."""
    provider = publish.provider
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
    assert provider.prepare(name, "test", public=True)[1] == "master"
    provider.start(name, "test", changed=False)
    assert calls[-2] == ("PATCH", f"/{name}/settings", {"json": {"sdk_type": "docker"}})
    assert calls[-1][:2] == ("POST", f"/{name}/deploy")
    info["sdk_type"] = "docker"
    info.update(status="Running", host="https://example.ms.show")
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, text="previous image"))
    assert not provider.ready(name, "test", "revision", fingerprint, 25)
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, text=fingerprint))
    assert provider.ready(name, "test", "revision", fingerprint, 25)
    with pytest.raises(ValueError, match="private"):
        provider.prepare(name, "test", public=False)
    info["visibility"] = "private"
    assert provider.ready(name, "test", "revision", fingerprint, 25)
    assert not provider.ready(name, "test", "revision", fingerprint, 31)
    logs.append(f"ReMe Space ready 35 {'b' * 64}")
    assert not provider.ready(name, "test", "revision", fingerprint, 25)


def test_modelscope_resolves_app_and_repository_urls(monkeypatch):
    """Both app domains resolve to the Studio confirmed by the control plane."""
    provider = publish.provider
    calls = []

    def request(_method, path, _token):
        calls.append(path)
        if path == "/my-team/demo":
            return {"id": "my-team/Demo", "host": "https://my-team-demo.ms.show"}
        missing = httpx.Response(404, request=httpx.Request("GET", "https://modelscope.cn"))
        raise httpx.HTTPStatusError("Studio not found", request=missing.request, response=missing)

    monkeypatch.setattr(provider, "request", request)
    assert provider.resolve_url("https://studio-my-team-demo.api-inference.modelscope.net", "test") == "my-team/Demo"
    assert provider.resolve_url("https://my-team-demo.ms.show/", "test") == "my-team/Demo"
    assert provider.resolve_url("https://www.modelscope.cn/studios/my-team/Demo", "test") == "my-team/Demo"
    with pytest.raises(ValueError, match="credentials"):
        provider.resolve_url("https://account@modelscope.cn/studios/my-team/Demo", "test")
    assert calls == ["/my/team-demo", "/my-team/demo"] * 2


@pytest.mark.parametrize(("existing", "method"), [([], "POST"), ([{"key": "LLM_API_KEY"}], "PUT")])
def test_modelscope_secret_adds_or_updates_only_a_private_studio(existing, method, monkeypatch):
    """Choose the correct Secret operation and refuse writes to public previews."""
    provider = publish.provider
    studio = {"visibility": "private"}
    writes = []

    def request(operation, path, _token, **kwargs):
        if operation == "GET":
            return {"secrets": existing} if path.endswith("/secrets") else studio
        writes.append((operation, path, kwargs["json"]))
        return None

    monkeypatch.setattr(provider, "request", request)
    provider.set_secret("me/copy", "test-token", "LLM_API_KEY", "test-value")
    studio["visibility"] = "public"
    with pytest.raises(ValueError, match="private Studio"):
        provider.set_secret("me/copy", "test-token", "LLM_API_KEY", "test-value")
    assert writes == [(method, "/me/copy/secrets", {"key": "LLM_API_KEY", "value": "test-value"})]
