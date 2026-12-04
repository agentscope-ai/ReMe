"""ModelScope's local workspace restore and independent OSSFS writer."""

import argparse
from contextlib import nullcontext
from functools import partial
import hashlib
from io import BufferedReader
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import stat
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from uuid import UUID, uuid4

import zstandard

CODEX_HOME = ".codex"
SYNC_INTERVAL = 30
AUDIT_INTERVAL = 300
_NATIVE_DIRS = {"sessions", "archived_sessions"}
_RESTORE_PENDING = ".restore-plan.json"
_SESSION_JOURNALS = {"sessions.jsonl", "inbox_read.jsonl", "inbox_unread.jsonl"}
_OBJECT_NAME = re.compile(r"([0-9]{20})-[0-9a-f]{32}")
_LOGGER = logging.getLogger(__name__)


class WorkspaceChanged(RuntimeError):
    """A local write overlapped snapshot capture."""


def require_ossfs(path):
    """Refuse to back up to the container's writable layer if the mount disappears."""
    path = path.resolve()
    matches = []
    for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines():
        fields, filesystem = line.split(" - ", 1)
        mount = Path(fields.split()[4])
        if path.is_relative_to(mount):
            matches.append((len(mount.parts), filesystem.split()[0]))
    if not matches or max(matches, key=lambda match: match[0])[1] != "fuse.ossfs":
        raise OSError(f"ModelScope OSSFS is not mounted at {path}")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _retry_read(read, *args):
    for delay in (0.1, 0.2, 0.4):
        try:
            return read(*args)
        except (FileNotFoundError, ValueError):
            sleep(delay)
    return read(*args)


def _versions(commits):
    def discover():
        versions = sorted(
            (path for path in commits.iterdir() if re.fullmatch(r"[0-9]{20}\.json", path.name)),
            reverse=True,
        )
        if not versions:
            raise FileNotFoundError(f"No snapshot manifest is visible in {commits}")
        return versions

    try:
        return _retry_read(discover)
    except FileNotFoundError:
        return []


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write(path, copy):
    """Publish an immutable object and flush it before verifying through the mount."""
    with path.open("xb") as stream:
        copy(stream)
        stream.flush()
        os.fsync(stream.fileno())


def _native(path):
    return (
        len(path.parts) >= 3
        and path.parts[0] == CODEX_HOME
        and path.parts[1] in _NATIVE_DIRS
        and path.name.startswith("rollout-")
        and path.name.endswith((".jsonl", ".jsonl.zst"))
    )


def _included(path):
    if path.parts[0] == CODEX_HOME:
        return _native(path)
    return not re.fullmatch(r"\.agent-[0-9a-f]{32}\.tmp", path.name)


def _journal(path):
    return path.parts[0] == "reme_agents" and path.name in _SESSION_JOURNALS


def _stamp(info):
    return info.st_mtime_ns, info.st_size, stat.S_IMODE(info.st_mode) & 0o777


def _identity(info):
    return [*_stamp(info), info.st_ino, info.st_dev, info.st_ctime_ns]


def _complete_journal(path):
    """Keep byte offsets intact while dropping a record still being appended."""
    with path.open("r+b") as stream:
        end = stream.seek(0, os.SEEK_END)
        while end:
            start = max(0, end - 65536)
            stream.seek(start)
            newline = stream.read(end - start).rfind(b"\n")
            if newline >= 0:
                return stream.truncate(start + newline + 1)
            end = start
        return stream.truncate(0)


def recovery_plan(workspace):
    """Keep restore progress outside the backed-up Codex history."""
    return workspace / CODEX_HOME / _RESTORE_PENDING


def _native_metadata(path, *, compressed=False):
    with path.open("rb") as raw:
        reader = BufferedReader(zstandard.ZstdDecompressor().stream_reader(raw)) if compressed else nullcontext(raw)
        with reader as stream:
            first = stream.readline()
            row = json.loads(first)
            length = path.stat().st_size
            if compressed:
                length = len(first) + sum(len(chunk) for chunk in iter(lambda: stream.read(1024 * 1024), b""))
    try:
        if row["type"] != "session_meta":
            raise ValueError("Missing Codex session metadata")
        meta = row["payload"]
        identifier = meta["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", identifier):
            raise ValueError("Invalid Codex session identifier")
        parent = meta.get("history_base")
        if parent is not None and (
            not isinstance(parent["thread_id"], str)
            or type(parent["end_byte_offset"]) is not int
            or parent["end_byte_offset"] < 0
        ):
            raise ValueError("Invalid Codex fork prefix")
        return {"id": identifier, "parent": parent, "length": length}
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid Codex session metadata") from exc


def restored_threads(workspace):
    """Find current archive locations even after an interrupted index rebuild."""
    plan = recovery_plan(workspace)
    if not plan.is_file():
        return []
    wanted = json.loads(plan.read_bytes())
    locations = {
        _native_metadata(path, compressed=path.suffix == ".zst")["id"]: directory == "archived_sessions"
        for directory in ("archived_sessions", "sessions")
        for path in (workspace / CODEX_HOME / directory).rglob("rollout-*.jsonl*")
        if _native(path.relative_to(workspace))
    }
    if wanted.keys() - locations.keys():
        raise ValueError("A restored Codex rollout is missing from the local workspace")
    return [(identifier, locations[identifier], archived) for identifier, archived in wanted.items()]


class WorkspaceSnapshots:
    """Restore verified files and publish immutable generations from one writer."""

    def __init__(self, workspace, root):
        self.workspace = Path(workspace)
        self.root = Path(root)
        self.objects = self.root / "objects"
        self.commits = self.root / "commits"
        self.staging = self.workspace.with_suffix(".snapshot-stage")
        self._generation = 0
        self._published = None
        self._files = None
        self._next_audit = 0

    def restore(self, *, legacy_root=None):
        """Install a verified workspace only on container cold start."""
        if self.workspace.is_dir():
            return
        self.workspace.parent.mkdir(parents=True, exist_ok=True)
        self.reset_staging()
        versions = _versions(self.commits)
        if not versions:
            if legacy_root is None and self.objects.is_dir() and any(self.objects.iterdir()):
                raise FileNotFoundError("Workspace snapshot objects exist without a committed manifest")
            self._restore({}, legacy_root=legacy_root)
            return
        readable_manifest = False
        for version in versions:
            try:
                files = _retry_read(self._read_manifest, version)
                readable_manifest = True
                self._restore(files)
                return
            except (FileNotFoundError, ValueError, zstandard.ZstdError) as exc:
                _LOGGER.warning("Skipping workspace snapshot %s: %s", version.name, exc)
        if legacy_root is not None and not readable_manifest:
            self._restore({}, legacy_root=legacy_root, require_legacy=True)
            return
        raise ValueError("No valid ModelScope workspace snapshot could be restored")

    @staticmethod
    def _read_manifest(path):
        try:
            data = json.loads(path.read_bytes())
            files = data["files"]
            if not isinstance(files, dict) or hashlib.sha256(_json(files)).hexdigest() != data["sha256"]:
                raise ValueError("Workspace manifest checksum mismatch")
            for name, entry in files.items():
                relative = Path(name)
                if (
                    not relative.parts
                    or relative.is_absolute()
                    or ".." in relative.parts
                    or relative.as_posix() != name
                    or not _included(relative)
                ):
                    raise ValueError(f"Invalid workspace snapshot path: {name}")
                if (
                    not _OBJECT_NAME.fullmatch(entry["object"])
                    or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
                    or len(entry["source"]) != 6
                    or any(type(value) is not int for value in entry["source"])
                    or type(entry["size"]) is not int
                ):
                    raise ValueError(f"Invalid workspace snapshot metadata: {name}")
                if not 0 <= entry["size"] <= entry["source"][1] or not 0 <= entry["source"][2] <= 0o777:
                    raise ValueError(f"Invalid workspace snapshot size or mode: {name}")
            if not WorkspaceSnapshots._valid_history(files):
                raise ValueError("Workspace snapshot has an incomplete Codex lineage")
            return files
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("Invalid workspace snapshot manifest") from exc

    @staticmethod
    def _verify(path, entry):
        if path.stat().st_size != entry["size"] or _digest(path) != entry["sha256"]:
            raise ValueError(f"Workspace snapshot checksum mismatch: {path.name}")

    def _restore_file(self, target, entry):
        shutil.copyfile(self.objects / entry["object"], target)
        self._verify(target, entry)

    def _restore(self, files, *, legacy_root=None, require_legacy=False):
        with TemporaryDirectory(prefix="restore-", dir=self.staging) as temporary:
            staged = Path(temporary) / "workspace"
            staged.mkdir()
            native = {}
            if legacy_root is not None:
                native = self._import_legacy(legacy_root, staged, require_legacy=require_legacy)
            for name, entry in files.items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                _retry_read(self._restore_file, target, entry)
                if _native(Path(name)) and target.suffix == ".zst":
                    with target.open("rb") as source, target.with_suffix("").open("xb") as output:
                        zstandard.ZstdDecompressor().copy_stream(source, output)
                    target.unlink()
                    target = target.with_suffix("")
                target.chmod(entry["source"][2])
                os.utime(target, ns=(entry["source"][0],) * 2)
                if _native(Path(name)):
                    native[entry["native"]["id"]] = Path(name).parts[1] == "archived_sessions"
            if native:
                recovery_plan(staged).write_bytes(_json(native))
            staged.rename(self.workspace)

    def _import_legacy(self, legacy_root, staged, *, require_legacy):
        """Seed a complete first snapshot before starting a worker on an upgraded Space."""
        checkpoints = legacy_root / "metadata" / "codex-snapshots"
        excluded = {self.root, checkpoints, legacy_root / CODEX_HOME}

        def ignore(directory, names):
            return {
                name
                for name in names
                if (path := Path(directory) / name) in excluded
                or path.is_symlink()
                or not (path.is_dir() or path.is_file())
            }

        if legacy_root.is_dir():
            shutil.copytree(legacy_root, staged, ignore=ignore, dirs_exist_ok=True)
        native = self._import_legacy_history(checkpoints, staged)
        seed = WorkspaceSnapshots(staged, self.root)
        if any(self._walk(staged)):
            seed.sync()
        elif require_legacy or (self.objects.is_dir() and any(self.objects.iterdir())):
            raise ValueError("No valid ModelScope workspace snapshot could be restored")
        return native

    def _import_legacy_history(self, checkpoints, staged):
        if not checkpoints.is_dir():
            return {}
        for manifest in _versions(checkpoints / "commits"):
            try:
                return _retry_read(self._restore_legacy_history, checkpoints, manifest, staged)
            except (FileNotFoundError, ValueError) as exc:
                _LOGGER.warning("Skipping legacy Codex snapshot %s: %s", manifest.name, exc)
        raise ValueError("No valid legacy Codex snapshot could be restored")

    def _restore_legacy_history(self, checkpoints, manifest, staged):
        with TemporaryDirectory(prefix="legacy-codex-", dir=staged.parent) as temporary:
            home = Path(temporary)
            try:
                envelope = json.loads(manifest.read_bytes())
                files = envelope["files"]
                if not isinstance(files, dict) or hashlib.sha256(_json(files)).hexdigest() != envelope["sha256"]:
                    raise ValueError("Legacy Codex manifest checksum mismatch")
                history, archives = {}, {}
                for identifier, entry in files.items():
                    relative = Path(entry["path"])
                    rollout = Path(CODEX_HOME) / relative
                    if (
                        relative.is_absolute()
                        or ".." in relative.parts
                        or not _native(rollout)
                        or not relative.name.endswith((f"-{UUID(identifier)}.jsonl", f"_{UUID(identifier)}.jsonl"))
                    ):
                        raise ValueError("Invalid legacy Codex rollout path")
                    obj = entry["object"]
                    if not re.fullmatch(r"[0-9a-f]{64}-[0-9a-f]{32}", obj):
                        raise ValueError("Invalid legacy Codex snapshot object")
                    target = home / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(checkpoints / "objects" / obj, target)
                    self._verify(target, {"size": entry["size"], "sha256": obj[:64]})
                    metadata = _native_metadata(target)
                    if metadata["id"] != identifier:
                        raise ValueError("Legacy Codex rollout identifier differs from its manifest")
                    history[rollout.as_posix()] = {"native": metadata}
                    archives[identifier] = relative.parts[0] == "archived_sessions"
                if not self._valid_history(history):
                    raise ValueError("Legacy Codex snapshot has an incomplete lineage")
            except (KeyError, TypeError) as exc:
                raise ValueError("Invalid legacy Codex snapshot manifest") from exc
            if history:
                home.rename(staged / CODEX_HOME)
            return archives

    @staticmethod
    def _walk(workspace):
        """Use directory descriptors so runtime path changes cannot follow symlinks."""

        def on_error(exc):
            raise exc

        for directory, children, names, fd in os.fwalk(workspace, onerror=on_error):
            parent = Path(directory).relative_to(workspace)
            if parent == Path(CODEX_HOME):
                children[:] = [name for name in children if name in _NATIVE_DIRS]
            names = set(names)
            for name in names:
                relative = parent / name
                if not _included(relative):
                    continue
                if _native(relative) and relative.suffix == ".zst" and relative.stem in names:
                    continue
                try:
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    yield relative, _identity(info), fd

    def _freeze(self, relative, signature, directory, stage, previous):
        if previous and signature == previous["source"]:
            return previous
        obj = f"{self._generation + 1:020d}-{uuid4().hex}"
        target = stage / obj
        fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as source, target.open("wb") as destination:
            remaining = signature[1]
            if _identity(os.fstat(source.fileno())) != signature:
                raise WorkspaceChanged(str(relative))
            while remaining:
                chunk = source.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise WorkspaceChanged(str(relative))
                destination.write(chunk)
                remaining -= len(chunk)
            if _identity(os.stat(relative.name, dir_fd=directory, follow_symlinks=False)) != signature:
                raise WorkspaceChanged(str(relative))
        native = _native(relative)
        compressed = native and relative.suffix == ".zst"
        size = _complete_journal(target) if (native and not compressed) or _journal(relative) else signature[1]
        if native and not size:
            raise WorkspaceChanged(str(relative))
        digest = _digest(target)
        entry = {"object": obj, "source": signature, "size": size, "sha256": digest}
        if native:
            entry["native"] = _native_metadata(target, compressed=compressed)
        if previous and previous["sha256"] == digest:
            entry["object"] = previous["object"]
            target.unlink()
        return entry

    @staticmethod
    def _valid_history(files):
        rollouts = {}
        for name, entry in files.items():
            if _native(Path(name)):
                identifier = entry["native"]["id"]
                if identifier in rollouts:
                    return False
                rollouts[identifier] = entry
        for entry in rollouts.values():
            if parent := entry["native"]["parent"]:
                ancestor = rollouts.get(parent["thread_id"])
                if ancestor is None or not 0 <= parent["end_byte_offset"] <= ancestor["native"]["length"]:
                    return False
        return True

    @staticmethod
    def _history_file(relative):
        path = Path(relative)
        return _native(path) or _journal(path)

    def _capture(self, stage):
        previous = self._files or {}
        files, history_scan = {}, {}
        recovering = recovery_plan(self.workspace).is_file()
        history_changed = recovering
        for relative, signature, directory in self._walk(self.workspace):
            name = relative.as_posix()
            history = self._history_file(name)
            if history:
                if recovering:
                    continue
                history_scan[name] = signature
            try:
                files[name] = self._freeze(relative, signature, directory, stage, previous.get(name))
            except (
                WorkspaceChanged,
                FileNotFoundError,
                NotADirectoryError,
                PermissionError,
                ValueError,
                zstandard.ZstdError,
            ):
                if name in previous:
                    files[name] = previous[name]
                history_changed |= history
                _LOGGER.debug("Deferred workspace file %s", name)
        for name in previous.keys() - files.keys():
            path = self.workspace / name
            if path.is_file() and not path.is_symlink():
                files[name] = previous[name]
                history_changed |= self._history_file(name)
        if not recovering and (history_scan or any(map(self._history_file, previous))):
            observed = {
                path.as_posix(): signature
                for path, signature, _ in self._walk(self.workspace)
                if self._history_file(path)
            }
            history_changed |= observed != history_scan or not self._valid_history(files)
        if history_changed:
            files = {name: entry for name, entry in files.items() if not self._history_file(name)}
            files.update({name: entry for name, entry in previous.items() if self._history_file(name)})
        if any(parent.as_posix() in files for name in files for parent in Path(name).parents):
            raise WorkspaceChanged("A workspace path changed between a file and a directory")
        return files

    def sync(self):
        """Publish stable changes without holding a lock in the ReMe process."""
        if monotonic() >= self._next_audit:
            self.audit()
        self.staging.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="sync-", dir=self.staging) as temporary:
            stage = Path(temporary)
            files = self._capture(stage)
            if files == self._files:
                return
            uploaded = 0
            for entry in files.values():
                source = stage / entry["object"]
                if not source.is_file():
                    continue
                target = self.objects / entry["object"]
                with source.open("rb") as stream:
                    _write(target, partial(shutil.copyfileobj, stream))
                _retry_read(self._verify, target, entry)
                uploaded += 1
            self._publish(files)
            _LOGGER.info("Workspace snapshot %s committed with %s new objects", self._generation, uploaded)

    def _publish(self, files):
        data = _json({"files": files, "sha256": hashlib.sha256(_json(files)).hexdigest()})
        self._generation += 1
        path = self.commits / f"{self._generation:020d}.json"
        try:
            _write(path, lambda stream: stream.write(data))
        except FileExistsError as exc:
            raise RuntimeError("Another writer published to this ModelScope workspace") from exc
        if _retry_read(self._read_manifest, path) != files:
            raise ValueError("Workspace manifest readback differs")
        self._files = files
        self._published = path

    def audit(self):
        """Revalidate reused objects before pruning, away from the 30-second upload path."""
        self.objects.mkdir(parents=True, exist_ok=True)
        self.commits.mkdir(exist_ok=True)
        versions = _versions(self.commits)
        if self._published is not None and self._published not in versions:
            raise FileNotFoundError("The last published workspace manifest is not visible")
        if not versions:
            self._next_audit = monotonic() + AUDIT_INTERVAL
            return
        self._generation = max(self._generation, int(versions[0].stem))
        good, verified = {}, set()
        for path in versions:
            try:
                files = _retry_read(self._read_manifest, path)
                for entry in files.values():
                    key = entry["object"], entry["sha256"], entry["size"]
                    if key not in verified:
                        _retry_read(self._verify, self.objects / entry["object"], entry)
                        verified.add(key)
            except (FileNotFoundError, ValueError) as exc:
                _LOGGER.warning("Unusable workspace snapshot %s: %s", path.name, exc)
                continue
            good[path] = files
            if len(good) == 2:
                break
        self._files = next(iter(good.values()), None)
        self._next_audit = monotonic() + AUDIT_INTERVAL
        if len(good) < 2:
            return
        self._published = next(iter(good))
        for version in versions:
            if version not in good:
                version.unlink(missing_ok=True)
        retained = {entry["object"] for files in good.values() for entry in files.values()}
        # A stale mount listing must not collect objects from a newer generation.
        frontier = self._published.stem
        for path in self.objects.iterdir():
            match = _OBJECT_NAME.fullmatch(path.name)
            if match and match[1] <= frontier and path.name not in retained:
                path.unlink(missing_ok=True)

    def reset_staging(self):
        """Clear staging left by a process that was killed while capturing or restoring."""
        if self.staging.is_dir():
            shutil.rmtree(self.staging)
        self.staging.mkdir()


def run_writer(workspace, root, stop):
    """Own the OSSFS writer lease and perform the final pass after a normal stop."""
    import fcntl

    snapshots = WorkspaceSnapshots(workspace, root)
    with workspace.with_suffix(".sync.lock").open("a", encoding="utf-8") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshots.reset_staging()
        while not stop.is_set():
            next_scan = monotonic() + SYNC_INTERVAL
            _sync_once(snapshots)
            stop.wait(max(0, next_scan - monotonic()))
        _sync_once(snapshots)


def _sync_once(snapshots):
    try:
        require_ossfs(snapshots.root)
        snapshots.sync()
    except (OSError, ValueError, WorkspaceChanged) as exc:
        _LOGGER.warning("Workspace sync deferred: %s", exc)


def main():
    """Run the deployment-owned backup process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("snapshots", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    run_writer(args.workspace, args.snapshots, stop)


if __name__ == "__main__":
    main()
