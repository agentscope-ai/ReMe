"""Build and publish a versioned ReMe bundle for a hosting platform."""

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile, ZipInfo

if __package__:
    from .. import space_cli
    from . import provider
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from deploy import space_cli
    from deploy.huggingface import provider

ROOT = Path(__file__).resolve().parent
PLATFORM = "huggingface"
TEMPLATE = ("app.py", "hosted.py", "reme.yaml", "README.md", "requirements.txt", "bucket_snapshots.py")
SHARED = ("workspace_runtime.py", "workspace_snapshots.py")
MANIFEST = "reme-space.json"


def release_files(version):
    """Restrict managed paths to the template and its two versioned universal wheels."""
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Invalid ReMe version")
    return (
        *TEMPLATE,
        *SHARED,
        f"reme_ai-{version}-py3-none-any.whl",
        f"reme_studio-{version}-py3-none-any.whl",
    )


def build(version, revision, output, wheels):
    """Pack the template with the matching ReMe and Studio distributions."""
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Expected a release version and its full Git commit")
    names = release_files(version)
    with ZipFile(wheels / f"reme_studio-{version}-py3-none-any.whl") as studio:
        if "reme_studio/static/space-preview.html" not in studio.namelist():
            raise ValueError("Build the Studio wheel with the hosted preview before publishing")
    files = {name: (ROOT / name).read_bytes() for name in TEMPLATE}
    files.update({name: (ROOT.parent / name).read_bytes() for name in SHARED})
    files.update({name: (wheels / name).read_bytes() for name in names if name.endswith(".whl")})
    metadata = {"platform": PLATFORM, "version": version, "revision": revision}
    files[MANIFEST] = json.dumps(metadata, sort_keys=True, indent=2).encode() + b"\n"
    with ZipFile(output, "w") as archive:
        for name, data in files.items():
            entry = ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)


def read_bundle(path):
    """Read the platform release; ZIP reads verify each entry's CRC."""
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read(MANIFEST))
        if metadata["platform"] != PLATFORM:
            raise ValueError(f"Expected a {PLATFORM} release bundle")
        names = release_files(metadata["version"])
        if sorted(archive.namelist()) != sorted((*names, MANIFEST)):
            raise ValueError("Unexpected Space bundle contents")
        return {name: archive.read(name) for name in archive.namelist()}


def update_files(repo, files):
    """Replace deployment files and remove older release wheels without reading old metadata."""
    if any((repo / name).is_symlink() or (repo / name).is_dir() for name in files):
        raise ValueError("Managed files must be regular files")
    for pattern in ("reme_ai-*-py3-none-any.whl", "reme_studio-*-py3-none-any.whl"):
        for path in repo.glob(pattern):
            if path.name not in files:
                path.unlink()
    for name, data in files.items():
        (repo / name).write_bytes(data)


def git(repo, *args, remote=None, token=None):
    """Run Git with non-interactive credentials scoped to the target."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    if token:
        value = base64.b64encode(f"oauth2:{token}".encode()).decode()
        env.update(
            GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0=f"http.{remote}.extraHeader",
            GIT_CONFIG_VALUE_0=f"Authorization: Basic {value}",
        )
    return subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "http.followRedirects=false",
            "-c",
            "credential.helper=",
            *args,
        ],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def publish(name, token, bundle, *, public=False):
    """Apply a release and wait for the target to run its published revision."""
    if not space_cli.SPACE_ID.fullmatch(name):
        raise ValueError("Expected a space ID in owner/name form")
    files = read_bundle(bundle)
    fingerprint = hashlib.sha256(files[MANIFEST]).hexdigest()
    remote, branch = provider.prepare(name, token, public=public)
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "space"
        git(tmp, "clone", "-q", "--depth=1", "--branch", branch, remote, str(repo), remote=remote, token=token)
        if (repo / ".gitattributes").is_symlink():
            raise ValueError("Expected a regular .gitattributes file")
        git(repo, "lfs", "install", "--local", "--skip-repo")
        git(repo, "lfs", "pull", "--include=*.whl", "origin", remote=remote, token=token)
        git(repo, "lfs", "track", "*.whl")
        update_files(repo, files)
        git(repo, "add", "--all", "--", ".")
        changed = bool(git(repo, "diff", "--cached", "--name-only").stdout)
        if changed:
            git(
                repo,
                "-c",
                "user.name=ReMe",
                "-c",
                "user.email=release@users.noreply.github.com",
                "commit",
                "-qm",
                f"Publish ReMe {json.loads(files[MANIFEST])['version']}",
            )
            # Hooks are disabled for remote checkouts. Upload the binary objects explicitly.
            git(repo, "lfs", "push", "origin", "HEAD", remote=remote, token=token)
            git(repo, "push", "origin", f"HEAD:refs/heads/{branch}", remote=remote, token=token)
        revision = git(repo, "rev-parse", "HEAD").stdout.strip()
        committed_at = int(git(repo, "show", "-s", "--format=%ct", "HEAD").stdout)
    if changed or not provider.ready(name, token, revision, fingerprint, committed_at):
        provider.start(name, token, changed=changed)
        deadline = time.monotonic() + 1200
        while not provider.ready(name, token, revision, fingerprint, committed_at):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{name}: release did not become ready; inspect the platform build and runtime logs")
            time.sleep(10)
    print(f"{name}: verified commit {revision}, bundle {fingerprint}")


def main():
    """Dispatch the release CLI."""
    space_cli.main(provider, build, publish, description=__doc__)


if __name__ == "__main__":
    main()
