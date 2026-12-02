"""Build and publish a versioned ReMe bundle for a hosting platform."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from zipfile import ZipFile, ZipInfo

if __package__:
    from .providers import huggingface, modelscope
else:
    from providers import huggingface, modelscope

ROOT = Path(__file__).resolve().parent
SHARED = ("hosted.py", "reme.yaml")
TEMPLATES = {
    "modelscope": ("app.py", "README.md", "Dockerfile"),
    "huggingface": ("app.py", "README.md", "requirements.txt"),
}
MANIFEST = "reme-space.json"
PROVIDERS = {"huggingface": huggingface, "modelscope": modelscope}


def sha(data):
    """Return the digest used by release manifests and readiness probes."""
    return hashlib.sha256(data).hexdigest()


def release_files(platform, version):
    """Restrict managed paths to the template and its two versioned universal wheels."""
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Invalid ReMe version")
    return (
        *SHARED,
        *TEMPLATES[platform],
        f"reme_ai-{version}-py3-none-any.whl",
        f"reme_studio-{version}-py3-none-any.whl",
    )


def build(platform, version, revision, output, wheels):
    """Pack the template with the matching ReMe and Studio distributions."""
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Expected a release version and its full Git commit")
    names = release_files(platform, version)
    with ZipFile(wheels / f"reme_studio-{version}-py3-none-any.whl") as studio:
        if "reme_studio/static/space-preview.html" not in studio.namelist():
            raise ValueError("Build the Studio wheel with the hosted preview before publishing")
    files = {name: (ROOT / name).read_bytes() for name in SHARED}
    files.update({name: (ROOT / platform / name).read_bytes() for name in TEMPLATES[platform]})
    files.update({name: (wheels / name).read_bytes() for name in names if name.endswith(".whl")})
    manifest = {
        "platform": platform,
        "version": version,
        "revision": revision,
        "files": {k: sha(v) for k, v in files.items()},
    }
    files[MANIFEST] = json.dumps(manifest, sort_keys=True, indent=2).encode() + b"\n"
    with ZipFile(output, "w") as archive:
        for name, data in files.items():
            entry = ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)


def read_bundle(path, platform):
    """Read and verify the exact managed files before contacting a host."""
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read(MANIFEST))
        if manifest["platform"] != platform:
            raise ValueError(f"Expected a {platform} release bundle")
        names = release_files(platform, manifest["version"])
        if sorted(archive.namelist()) != sorted((*names, MANIFEST)):
            raise ValueError("Unexpected Space bundle contents")
        files = {name: archive.read(name) for name in archive.namelist()}
    if manifest["files"] != {k: sha(files[k]) for k in names}:
        raise ValueError("Space bundle checksum mismatch")
    return files


def update_files(repo, files):
    """Check every managed file first. A conflict must leave the copy untouched."""
    marker = repo / MANIFEST
    if any((repo / name).is_symlink() for name in files):
        raise ValueError("Managed files must be regular files")
    obsolete = set()
    if marker.is_file():
        manifest = json.loads(marker.read_bytes())
        previous = manifest["files"]
        allowed = {name for platform in TEMPLATES for name in release_files(platform, manifest["version"])}
        if not previous or not previous.keys() <= allowed:
            raise ValueError("Unrecognized ReMe Space manifest")
        obsolete = previous.keys() - files.keys()
        for name in previous.keys() | (files.keys() - {MANIFEST}):
            path = repo / name
            if name not in previous and not path.exists():
                continue
            expected = {previous.get(name)}
            if name in files:
                expected.add(sha(files[name]))
            if path.is_symlink() or not path.is_file() or sha(path.read_bytes()) not in expected:
                raise ValueError(f"Resolve the local change to {name} before updating")
    elif {p.name for p in repo.iterdir()} - {".git", ".gitattributes", ".gitignore", "README.md"}:
        raise ValueError("Target already contains an unmanaged application")
    for name in obsolete:
        (repo / name).unlink()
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


def publish(platform, name, token, bundle, *, public=False):
    """Apply a release and wait for the target to run its published revision."""
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", name, re.ASCII):
        raise ValueError("Expected a space ID in owner/name form")
    provider = PROVIDERS[platform]
    files = read_bundle(bundle, platform)
    fingerprint = sha(files[MANIFEST])
    remote, branch = provider.prepare(name, token, public=public)
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "space"
        git(tmp, "clone", "-q", "--depth=1", "--branch", branch, remote, str(repo), remote=remote, token=token)
        if not public and not (repo / MANIFEST).is_file():
            raise ValueError("Duplicate a published ReMe template before updating a private copy")
        if provider is huggingface:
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
            if provider is huggingface:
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
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("build")
    pack.add_argument("platform", choices=PROVIDERS)
    pack.add_argument("--version", required=True)
    pack.add_argument("--revision", required=True)
    pack.add_argument("--wheels", type=Path, required=True, help="Directory containing both release wheels")
    pack.add_argument("--output", type=Path, required=True)
    push = commands.add_parser("publish")
    push.add_argument("platform", choices=PROVIDERS)
    push.add_argument("--space", help="Existing private copy; defaults to the platform's official public template")
    push.add_argument("--public", action="store_true", help="Create or update a public template")
    push.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args.platform, args.version, args.revision, args.output, args.wheels)
        return
    provider = PROVIDERS[args.platform]
    token = os.getenv(provider.TOKEN)
    if not token:
        parser.error(f"Set {provider.TOKEN} on the publishing machine")
    try:
        publish(
            args.platform,
            args.space or provider.OFFICIAL,
            token,
            args.bundle,
            public=args.public or not args.space,
        )
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Git operation failed (exit {error.returncode}); check access and concurrent updates.\n")


if __name__ == "__main__":
    main()
