"""Hosted workspace capture, immutable snapshots, and cold recovery."""

from contextlib import nullcontext
import hashlib
from io import BufferedReader
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

import zstandard

CODEX_HOME = ".codex"
SNAPSHOT_PREFIX = "snapshots"
SYNC_INTERVAL = 30
AUDIT_INTERVAL = 300
_NATIVE_DIRS = {"sessions", "archived_sessions"}
_RESTORE_PENDING = ".restore-plan.json"
_SESSION_JOURNALS = {"sessions.jsonl", "inbox_read.jsonl", "inbox_unread.jsonl"}
_OBJECT_NAME = re.compile(r"([0-9]{20})-[0-9a-f]{32}")
_LOGGER = logging.getLogger(__name__)


class WorkspaceChanged(RuntimeError):
    """A local write overlapped snapshot capture."""


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _retry_read(read, *args):
    for delay in (0.1, 0.2, 0.4):
        try:
            return read(*args)
        except (FileNotFoundError, ValueError):
            sleep(delay)
    return read(*args)


def _versions(storage):
    def discover():
        versions = sorted(
            (name for name in storage.list("commits") if re.fullmatch(r"[0-9]{20}\.json", name)),
            reverse=True,
        )
        if not versions:
            raise FileNotFoundError("No snapshot manifest is visible")
        return versions

    try:
        return _retry_read(discover)
    except FileNotFoundError:
        return []


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_object(path, entry):
    """Verify the content selected by a committed snapshot."""
    if path.stat().st_size != entry["size"] or _digest(path) != entry["sha256"]:
        raise ValueError(f"Workspace snapshot checksum mismatch: {path.name}")


class DirectorySnapshotStore:
    """Access immutable snapshot files through a mounted filesystem."""

    def __init__(self, root, check_mount):
        self.root = Path(root)
        self.check_mount = check_mount

    def check(self):
        """Detect an unavailable mount before reading or writing snapshots."""
        self.check_mount(self.root)

    def list(self, prefix):
        """List object names within a snapshot directory."""
        directory = self.root / prefix
        return [path.name for path in directory.iterdir() if path.is_file()] if directory.is_dir() else []

    def download(self, files):
        """Copy snapshot files to local staging paths."""
        for key, target in files:
            shutil.copyfile(self.root / key, target)

    def upload(self, files):
        """Create immutable files and flush them to the mount."""
        for key, source in files:
            target = self.root / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                if isinstance(source, bytes):
                    stream.write(source)
                else:
                    with source.open("rb") as data:
                        shutil.copyfileobj(data, stream)
                stream.flush()
                os.fsync(stream.fileno())

    def verify(self, entries):
        """Read back objects from the mount without a staging copy."""
        for entry in entries:
            verify_object(self.root / "objects" / entry["object"], entry)

    def delete(self, keys):
        """Remove the selected unreachable snapshot files."""
        for key in keys:
            (self.root / key).unlink(missing_ok=True)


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

    def __init__(self, workspace, storage):
        self.workspace = Path(workspace)
        self.storage = storage
        self.staging = self.workspace.with_suffix(".snapshot-stage")
        self._generation = 0
        self._published = None
        self._files = None
        self._next_audit = 0

    def restore(self):
        """Install a verified workspace only on container cold start."""
        if self.workspace.is_dir():
            return
        self.storage.check()
        self.workspace.parent.mkdir(parents=True, exist_ok=True)
        self.reset_staging()
        versions = _versions(self.storage)
        if not versions:
            if self.storage.list("objects"):
                raise FileNotFoundError("Workspace snapshot objects exist without a committed manifest")
            self._restore({})
            return
        for version in versions:
            try:
                self._restore(_retry_read(self._read_manifest, version))
                return
            except (FileNotFoundError, ValueError, zstandard.ZstdError) as exc:
                _LOGGER.warning("Skipping workspace snapshot %s: %s", version, exc)
        raise ValueError("No valid workspace snapshot could be restored")

    def _read_manifest(self, name):
        with TemporaryDirectory(prefix="manifest-", dir=self.staging) as temporary:
            path = Path(temporary) / name
            self.storage.download([(f"commits/{name}", path)])
            return self._decode_manifest(path.read_bytes())

    @staticmethod
    def _decode_manifest(content):
        try:
            data = json.loads(content)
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

    def _restore(self, files):
        with TemporaryDirectory(prefix="restore-", dir=self.staging) as temporary:
            staged = Path(temporary) / "workspace"
            staged.mkdir()
            native, objects = {}, []
            for name, entry in files.items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                objects.append((f"objects/{entry['object']}", target))
            _retry_read(self.storage.download, objects)
            for name, entry in files.items():
                target = staged / name
                verify_object(target, entry)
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

    def _walk(self):
        """Use directory descriptors so runtime path changes cannot follow symlinks."""

        def on_error(exc):
            raise exc

        for directory, children, names, fd in os.fwalk(self.workspace, onerror=on_error):
            parent = Path(directory).relative_to(self.workspace)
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
        for relative, signature, directory in self._walk():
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
            observed = {path.as_posix(): signature for path, signature, _ in self._walk() if self._history_file(path)}
            history_changed |= observed != history_scan or not self._valid_history(files)
        if history_changed:
            files = {name: entry for name, entry in files.items() if not self._history_file(name)}
            files.update({name: entry for name, entry in previous.items() if self._history_file(name)})
        if any(parent.as_posix() in files for name in files for parent in Path(name).parents):
            raise WorkspaceChanged("A workspace path changed between a file and a directory")
        return files

    def sync(self):
        """Publish stable changes without holding a lock in the ReMe process."""
        self.storage.check()
        self.staging.mkdir(exist_ok=True)
        if monotonic() >= self._next_audit:
            self.audit()
        with TemporaryDirectory(prefix="sync-", dir=self.staging) as temporary:
            stage = Path(temporary)
            files = self._capture(stage)
            if files == self._files:
                return
            changed = [entry for entry in files.values() if (stage / entry["object"]).is_file()]
            self.storage.upload([(f"objects/{entry['object']}", stage / entry["object"]) for entry in changed])
            _retry_read(self.storage.verify, changed)
            self._publish(files)
            _LOGGER.info("Workspace snapshot %s committed with %s new objects", self._generation, len(changed))

    def _publish(self, files):
        data = _json({"files": files, "sha256": hashlib.sha256(_json(files)).hexdigest()})
        self._generation += 1
        name = f"{self._generation:020d}.json"
        try:
            self.storage.upload([(f"commits/{name}", data)])
        except FileExistsError as exc:
            raise RuntimeError("Another writer published to this workspace") from exc
        if _retry_read(self._read_manifest, name) != files:
            raise ValueError("Workspace manifest readback differs")
        self._files = files
        self._published = name

    def audit(self):
        """Revalidate reused objects before pruning, away from the 30-second upload path."""
        self.staging.mkdir(exist_ok=True)
        versions = _versions(self.storage)
        if self._published is not None and self._published not in versions:
            raise FileNotFoundError("The last published workspace manifest is not visible")
        if not versions:
            self._publish({})
            self._next_audit = monotonic() + AUDIT_INTERVAL
            return
        self._generation = max(self._generation, int(versions[0][:-5]))
        good, verified = {}, set()
        for name in versions:
            try:
                files = _retry_read(self._read_manifest, name)
                unverified = {(entry["object"], entry["sha256"], entry["size"]): entry for entry in files.values()}
                _retry_read(self.storage.verify, [entry for key, entry in unverified.items() if key not in verified])
                verified.update(unverified)
            except (FileNotFoundError, ValueError) as exc:
                _LOGGER.warning("Unusable workspace snapshot %s: %s", name, exc)
                continue
            good[name] = files
            if len(good) == 2:
                break
        self._files = next(iter(good.values()), None)
        self._next_audit = monotonic() + AUDIT_INTERVAL
        if len(good) < 2:
            return
        self._published = next(iter(good))
        self.storage.delete([f"commits/{name}" for name in versions if name not in good])
        retained = {entry["object"] for files in good.values() for entry in files.values()}
        # A stale listing must not collect objects from a newer generation.
        frontier = self._published[:-5]
        obsolete = []
        for name in self.storage.list("objects"):
            match = _OBJECT_NAME.fullmatch(name)
            if match and match[1] <= frontier and name not in retained:
                obsolete.append(f"objects/{name}")
        self.storage.delete(obsolete)

    def reset_staging(self):
        """Clear staging left by a process that was killed while capturing or restoring."""
        if self.staging.is_dir():
            shutil.rmtree(self.staging)
        self.staging.mkdir()


def run_writer(workspace, storage, stop):
    """Own the workspace writer lease and perform the final pass after a normal stop."""
    import fcntl

    snapshots = WorkspaceSnapshots(workspace, storage)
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
        snapshots.sync()
    except (OSError, ValueError, WorkspaceChanged) as exc:
        _LOGGER.warning("Workspace sync deferred: %s", exc)
