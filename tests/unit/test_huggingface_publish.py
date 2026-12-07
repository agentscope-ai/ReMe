"""Each platform release updates its managed files without touching user-owned data."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile, ZipInfo

import pytest

from deploy.huggingface import publish
from deploy.modelscope import publish as modelscope_publish


def build_bundle(output, version, revision):
    """Supply stand-in wheel bytes for deployment and release transport tests."""
    (output.parent / f"reme_ai-{version}-py3-none-any.whl").write_bytes(b"reme")
    with ZipFile(output.parent / f"reme_studio-{version}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(ZipInfo("reme_studio/static/space-preview.html"), b"<html><!--space-setup--></html>")
    publish.build(version, revision, output, output.parent)


def test_bundle_reproducible_and_verified(tmp_path):
    """A reproducible archive rejects a foreign platform, extra paths and corrupt bytes."""
    one, two = tmp_path / "one.zip", tmp_path / "two.zip"
    for output in (one, two):
        build_bundle(output, "1.2.3", "a" * 40)
    assert one.read_bytes() == two.read_bytes()
    with ZipFile(one) as archive:
        assert all(entry.external_attr >> 16 == 0o100644 for entry in archive.infolist())
    files = publish.read_bundle(one)
    assert json.loads(files[publish.MANIFEST]) == {
        "platform": publish.PLATFORM,
        "version": "1.2.3",
        "revision": "a" * 40,
    }
    assert "reme_ai-1.2.3-py3-none-any.whl" in files
    assert {"workspace_snapshots.py", "workspace_runtime.py", "bucket_snapshots.py"} <= files.keys()
    foreign = tmp_path / "foreign.zip"
    with ZipFile(foreign, "w") as archive:
        for name, data in files.items():
            if name == publish.MANIFEST:
                data = data.replace(publish.PLATFORM.encode(), b"other-platform")
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="release bundle"):
        publish.read_bundle(foreign)
    with ZipFile(two, "a") as archive:
        archive.writestr("../outside.py", b"unexpected")
    with pytest.raises(ValueError, match="contents"):
        publish.read_bundle(two)
    damaged = bytearray(one.read_bytes())
    damaged[damaged.index(files["app.py"])] ^= 1
    two.write_bytes(damaged)
    with pytest.raises(BadZipFile, match="CRC"):
        publish.read_bundle(two)


@pytest.mark.parametrize("old_metadata", [None, '{"files":{"rollout_snapshots.py":"old"}}', "invalid metadata"])
def test_publish_replaces_deployment_files_without_reading_old_metadata(tmp_path, old_metadata):
    """Release code is replaced while other files and nested workspace data stay intact."""
    bundle = tmp_path / "release.zip"
    build_bundle(bundle, "1.0.0", "a" * 40)
    repo = tmp_path / "repo"
    repo.mkdir()
    publish.update_files(repo, publish.read_bundle(bundle))
    (repo / "reme.yaml").write_text("custom")
    (repo / "app.py").write_text("custom app")
    if old_metadata is None:
        (repo / publish.MANIFEST).unlink()
    else:
        (repo / publish.MANIFEST).write_text(old_metadata)
    workspace = repo / "workspace"
    workspace.mkdir()
    (workspace / "MEMORY.md").write_text("user memory")
    (workspace / "reme_ai-1.0.0-py3-none-any.whl").write_bytes(b"user file")
    build_bundle(bundle, "1.0.1", "b" * 40)
    (repo / "notes.md").write_text("private")
    files = publish.read_bundle(bundle)
    publish.update_files(repo, files)
    assert all((repo / name).read_bytes() == data for name, data in files.items())
    assert not (repo / "reme_ai-1.0.0-py3-none-any.whl").exists()
    assert not (repo / "reme_studio-1.0.0-py3-none-any.whl").exists()
    assert (repo / "reme_ai-1.0.1-py3-none-any.whl").is_file()
    assert (repo / "notes.md").read_text() == "private"
    assert (workspace / "MEMORY.md").read_text() == "user memory"
    assert (workspace / "reme_ai-1.0.0-py3-none-any.whl").read_bytes() == b"user file"


@pytest.mark.parametrize("publisher", [publish, modelscope_publish])
@pytest.mark.parametrize("kind", ["symlink", "directory"])
def test_publish_rejects_non_regular_targets_before_replacing_files(tmp_path, publisher, kind):
    """A deployment path cannot redirect writes outside the repository."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("previous")
    outside = tmp_path / "outside.yaml"
    outside.write_text("user data")
    target = repo / "reme.yaml"
    if kind == "symlink":
        target.symlink_to(outside)
    else:
        target.mkdir()
    with pytest.raises(ValueError, match="regular files"):
        publisher.update_files(repo, {"app.py": b"new", "reme.yaml": b"new config"})
    assert (repo / "app.py").read_text() == "previous"
    assert outside.read_text() == "user data"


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
    with pytest.raises(RuntimeError, match="temporary"):
        publish.publish("me/copy", "local-test", path)
    publish.publish("me/copy", "local-test", path)
    publish.publish("me/copy", "local-test", path)
    assert count == [True, False]


@pytest.mark.parametrize("publisher", [publish, modelscope_publish])
@pytest.mark.parametrize(
    ("options", "target", "public"),
    [
        ([], None, True),
        (["--space", "me/copy"], "me/copy", False),
        (["--space", "me/copy", "--public"], "me/copy", True),
        (["--url", "https://example.test", "--visibility", "public"], "me/resolved", True),
        (["--space", "https://example.test", "--visibility", "private"], "me/resolved", False),
    ],
)
def test_publish_cli_defaults_and_target_selection(publisher, options, target, public, monkeypatch):
    """The URL and visibility flags preserve the existing publish defaults."""
    provider = publisher.provider
    calls = []
    monkeypatch.setenv(provider.TOKEN, "test-token")
    monkeypatch.setattr(provider, "resolve_url", lambda _url, _token: "me/resolved")
    monkeypatch.setattr(sys, "argv", ["publish.py", "publish", "--bundle", "release.zip", *options])
    monkeypatch.setattr(publisher, "publish", lambda *args, **kwargs: calls.append((args, kwargs)))
    publisher.main()
    assert calls == [((target or provider.OFFICIAL, "test-token", Path("release.zip")), {"public": public})]


@pytest.mark.parametrize("publisher", [publish, modelscope_publish])
def test_set_secret_needs_explicit_target_and_hides_key_value(publisher, monkeypatch, capsys):
    """A missing target must never write a secret to the public template."""
    provider = publisher.provider
    calls = []
    monkeypatch.setenv(provider.TOKEN, "test-token")
    monkeypatch.setenv("LLM_API_KEY", "test-secret-value")
    monkeypatch.setattr(provider, "set_secret", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", ["publish.py", "set-secret"])
    with pytest.raises(SystemExit) as error:
        publisher.main()
    assert error.value.code == 2
    assert not calls
    monkeypatch.setattr(sys, "argv", ["publish.py", "set-secret", "--space", "me/private-copy"])
    publisher.main()
    assert calls == [("me/private-copy", "test-token", "LLM_API_KEY", "test-secret-value")]
    output = capsys.readouterr()
    assert "Set LLM_API_KEY on me/private-copy" in output.out
    assert "test-secret-value" not in output.out + output.err


def test_huggingface_runtime_url_uses_canonical_hostname(monkeypatch):
    """A hyphenated owner is resolved by matching the hostname returned by the Hub."""
    hub = pytest.importorskip("huggingface_hub")
    provider = publish.provider
    host = "https://team-tools-demo.hf.space"
    info = {
        "team/tools-demo": SimpleNamespace(host="https://other.hf.space", id="team/Tools-Demo"),
        "team-tools/demo": SimpleNamespace(host=host, id="team-tools/Demo"),
    }
    monkeypatch.setattr(hub, "HfApi", lambda **_kwargs: SimpleNamespace(space_info=info.__getitem__))
    assert provider.resolve_url(host, "test-token") == "team-tools/Demo"
    assert provider.resolve_url("https://huggingface.co/spaces/team-tools/Demo/", "test-token") == "team-tools/Demo"
    with pytest.raises(ValueError, match="Hugging Face"):
        provider.resolve_url("https://team-tools-demo.hf.space.example.org", "test-token")


def test_huggingface_secret_requires_private_space(monkeypatch):
    """Only a private Space receives a secret write."""
    hub = pytest.importorskip("huggingface_hub")
    info = SimpleNamespace(private=True)
    calls = []
    api = SimpleNamespace(space_info=lambda _name: info, add_space_secret=lambda *args: calls.append(args))
    monkeypatch.setattr(hub, "HfApi", lambda **_kwargs: api)
    publish.provider.set_secret("me/copy", "test-token", "LLM_API_KEY", "test-value")
    info.private = False
    with pytest.raises(ValueError, match="private Space"):
        publish.provider.set_secret("me/copy", "test-token", "LLM_API_KEY", "test-value")
    assert calls == [("me/copy", "LLM_API_KEY", "test-value")]
