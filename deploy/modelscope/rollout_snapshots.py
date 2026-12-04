"""ModelScope's immutable checkpoints for a single worker's local Codex history."""

import fcntl
from hashlib import sha256
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from time import sleep
from uuid import UUID, uuid4


class _PendingHistory(Exception):
    """The native writer has not finished the requested JSONL record yet."""


def _digest(data):
    return sha256(data).hexdigest()


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _read_checked(path, validate):
    """Retry fresh objects that are briefly missing or incomplete after close on the mount."""
    for delay in (0.1, 0.2, 0.3):
        try:
            return validate(path.read_bytes())
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            sleep(delay)
    return validate(path.read_bytes())


def _read_object(path):
    def validate(data):
        if _digest(data) != path.name[:64]:
            raise ValueError(f"Snapshot checksum mismatch: {path.name}")
        return data

    return _read_checked(path, validate)


def _can_reuse(path, data):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        if stream.read(len(data)) != data:
            return False
        # A process crash can leave a partial line after the last confirmed byte.
        try:
            return all(line.endswith(b"\n") and isinstance(json.loads(line), dict) for line in stream)
        except ValueError:
            return False


def _rollout(relative, thread_id):
    path = Path(relative)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.parts[:1] not in (("sessions",), ("archived_sessions",))
        or not path.name.startswith("rollout-")
        or not path.name.endswith((f"-{UUID(thread_id)}.jsonl", f"_{UUID(thread_id)}.jsonl"))
    ):
        raise ValueError(f"Invalid snapshot rollout: {relative}")
    return path


class RolloutSnapshots:
    """Only published manifests select restorable bytes. Active JSONL never lives on ossfs."""

    def __init__(self, active_home, snapshot_dir):
        self.home = Path(active_home).resolve()
        self.root = Path(snapshot_dir).resolve()
        self.objects = self.root / "objects"
        self.commits = self.root / "commits"
        self._owner = self.home / ".reme-snapshot-store"
        self._restore_pending = self.home / ".reme-restore-pending"
        self._lock = Lock()
        self._lease = None
        self._generation = 0
        self._history = []
        self._files = {}

    def validate_home(self):
        """Reject a local Codex home already owned by a different snapshot store."""
        if self.home.exists() and (not self._owner.is_file() or self._owner.read_text() != str(self.root)):
            raise ValueError("The local Codex directory belongs to another store")

    def start(self):
        """Restore before any native client opens its SQLite state or creates a thread."""
        self.home.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._lease = self.home.with_suffix(".lock").open("a+b")  # pylint: disable=consider-using-with
        fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.validate_home()
        self.root.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.root.mkdir()
            self.objects.mkdir()
            self.commits.mkdir()
        except FileExistsError:
            # An ossfs parent may appear new while its children already exist.
            # The existing store must publish its own first manifest.
            pass
        else:
            self._publish({})
        for attempt in range(4):
            try:
                versions = sorted(
                    (path for path in self.commits.iterdir() if re.fullmatch(r"[0-9]{20}\.json", path.name)),
                    reverse=True,
                )
            except FileNotFoundError:
                versions = []
            if versions:
                break
            sleep(0.1 * (attempt + 1))
        if not versions:
            raise ValueError("No committed ModelScope snapshot is visible")
        self._generation = int(versions[0].stem)
        self._history.clear()
        valid_manifests = []
        for version in versions:
            try:
                files = self._manifest(version)
                if not valid_manifests:
                    self._restore(files)
            except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
                logging.getLogger(__name__).warning("Ignoring unreadable snapshot %s: %s", version.name, exc)
                failure = exc
                continue
            valid_manifests.append((version, files))
        if not valid_manifests:
            raise RuntimeError("No readable ModelScope snapshot") from failure
        self._files = valid_manifests[0][1]
        self._history = list(reversed(valid_manifests))
        if self._restore_pending.exists():
            return [(key, Path(entry["path"]).parts[0] == "archived_sessions") for key, entry in self._files.items()]
        return []

    def finish_restore(self):
        """Mark native indexes ready only after every restored thread can be projected."""
        self._restore_pending.unlink()

    def _restore(self, files):
        """Validate the entire generation in a local directory before installing it."""
        with TemporaryDirectory(dir=self.home.parent, prefix=".restore-") as staging:
            restored = Path(staging) / "codex"
            restored.mkdir(mode=0o700)
            reuse_local = self.home.exists() and not self._restore_pending.exists()
            warm = reuse_local
            for identifier, entry in files.items():
                path = restored / _rollout(entry["path"], identifier)
                obj = entry["object"]
                data = _read_object(self.objects / obj)
                if len(data) != entry["size"]:
                    raise ValueError("Invalid snapshot object length")
                path.parent.mkdir(parents=True, exist_ok=True)
                if reuse_local:
                    current = self.home / path.relative_to(restored)
                    if current.resolve().is_relative_to(self.home) and _can_reuse(current, data):
                        # Keep complete local appends even if another thread needs repair.
                        os.link(current.resolve(), path)
                        continue
                warm = False
                path.write_bytes(data)
            if warm:
                return
            (restored / self._owner.name).write_text(str(self.root))
            if files:
                (restored / self._restore_pending.name).touch()
            previous = Path(staging) / "previous"
            if self.home.exists():
                self.home.rename(previous)
            try:
                restored.rename(self.home)
            except OSError:
                if previous.exists():
                    previous.rename(self.home)
                raise

    @staticmethod
    def _manifest(path):
        def validate(data):
            envelope = json.loads(data)
            files = envelope["files"]
            raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
            if not isinstance(files, dict) or _digest(raw) != envelope["sha256"]:
                raise ValueError("Snapshot manifest checksum mismatch")
            for identifier, entry in files.items():
                _rollout(entry["path"], identifier)
                if not re.fullmatch(r"[0-9a-f]{64}-[0-9a-f]{32}", entry["object"]):
                    raise ValueError("Invalid snapshot object name")
                if type(entry["size"]) is not int or entry["size"] < 1:
                    raise ValueError("Invalid snapshot object length")
            return files

        return _read_checked(path, validate)

    def _publish(self, files):
        data = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        payload = json.dumps({"sha256": _digest(data), "files": files}, separators=(",", ":")).encode()
        next_generation = self._generation + 1
        path = self.commits / f"{next_generation:020d}.json"
        try:
            _write(path, payload)
        except FileExistsError:
            # An existing valid slot is idempotent only for exactly the same version.
            if self._manifest(path) != files:
                raise RuntimeError("Conflicting snapshot generation; reopen the snapshot store") from None
        except OSError:
            # An interrupted create can leave an unreadable slot. Never overwrite it on retry.
            self._generation = next_generation
            raise
        self._generation = next_generation
        if self._manifest(path) != files:
            raise ValueError("Published snapshot differs from the local manifest")
        self._files = files
        self._history.append((path, files))

    def _collect(self):
        """Only collect objects from a known superseded manifest after two newer commits."""
        while len(self._history) > 2:
            path, expired = self._history[0]
            kept = {entry["object"] for _, files in self._history[1:] for entry in files.values()}
            path.unlink(missing_ok=True)
            for entry in expired.values():
                if entry["object"] not in kept:
                    (self.objects / entry["object"]).unlink(missing_ok=True)
            self._history.pop(0)

    def confirm(self, path, identifier, *, message_id=None, turn_id=None):
        """Commit the target and the parent prefixes on which its durable history depends."""
        with self._lock:
            files = self._files.copy()
            for attempt in range(8):
                try:
                    self._capture(Path(path), identifier, files, set(), message_id=message_id, turn_id=turn_id)
                    break
                except _PendingHistory:
                    if attempt == 7:
                        raise
                    sleep(0.1 * (attempt + 1))
            if files != self._files:
                self._publish(files)
            try:
                self._collect()
            except OSError as exc:
                logging.getLogger(__name__).warning("Snapshot retention will retry: %s", exc)

    def _capture(self, path, identifier, files, seen, *, message_id=None, turn_id=None):
        relative = _rollout(str(path.resolve().relative_to(self.home)), identifier)
        if identifier in seen:
            raise ValueError("Cyclic Codex history")
        seen.add(identifier)
        with path.open("rb") as stream:
            data = stream.read(os.fstat(stream.fileno()).st_size)
        data = data[: data.rfind(b"\n") + 1]
        if not data:
            raise _PendingHistory("No complete Codex history record")
        rows = (json.loads(line) for line in BytesIO(data))
        first = next(rows)
        meta = first["payload"]
        if first["type"] != "session_meta" or meta["id"] != identifier:
            raise ValueError("Unexpected Codex session metadata")
        prior = files.get(identifier)
        if prior and _digest(data[: prior["size"]]) != prior["object"][:64]:
            raise ValueError("Previously confirmed Codex history changed")
        matched = not (message_id or turn_id)
        previous = first.get("ordinal")
        for row in rows:
            ordinal = row.get("ordinal")
            if previous is not None and ordinal != previous + 1:
                raise ValueError("Nonconsecutive Codex history ordinals")
            previous = ordinal
            if not matched:
                matched = self._matches(row, message_id, turn_id)
        parent = meta.get("history_base")
        if not matched and not (parent and message_id):
            raise _PendingHistory("Requested Codex write is not yet present in the frozen prefix")
        if parent:
            parent_id = str(UUID(parent["thread_id"]))
            paths = [
                candidate
                for directory in ("sessions", "archived_sessions")
                for candidate in (self.home / directory).rglob(f"rollout-*{parent_id}.jsonl")
            ]
            if len(paths) == 1:
                self._capture(paths[0], parent_id, files, seen)
            elif paths or parent_id not in files:
                raise ValueError("Missing or ambiguous native parent rollout")
            entry = files[parent_id]
            boundary = parent["end_byte_offset"]
            if type(boundary) is not int or not 0 <= boundary <= entry["size"]:
                raise ValueError("Invalid native parent prefix")
            if boundary:
                # The native cold file may already be compressed. The retained object is uncompressed.
                parent_path = paths[0] if paths else self.objects / entry["object"]
                with parent_path.open("rb") as stream:
                    stream.seek(boundary - 1)
                    if stream.read(1) != b"\n":
                        raise ValueError("Parent prefix ends inside a record")
            if not matched and not self._inherited_message(parent, files, message_id):
                raise _PendingHistory("Requested Codex message is not present in the fork prefix")
        digest = _digest(data)
        if prior and prior["object"][:64] == digest:
            obj = prior["object"]
        else:
            obj = f"{digest}-{uuid4().hex}"
            _write(self.objects / obj, data)
            _read_object(self.objects / obj)
        files[identifier] = {"path": relative.as_posix(), "size": len(data), "object": obj}

    def _inherited_message(self, parent, files, message_id):
        """Match an existing append only within the byte range inherited by the fork."""
        while parent and parent["end_byte_offset"]:
            entry = files[parent["thread_id"]]
            data = _read_object(self.objects / entry["object"])[: parent["end_byte_offset"]]
            rows = (json.loads(line) for line in BytesIO(data))
            parent = next(rows)["payload"].get("history_base")
            if any(self._matches(row, message_id, None) for row in rows):
                return True
        return False

    @staticmethod
    def _matches(row, message_id, turn_id):
        payload = row["payload"]
        if message_id:
            native_id = payload.get("id", "")
            return (
                row["type"] == "response_item"
                and payload.get("type") == "message"
                and isinstance(native_id, str)
                and native_id.startswith("reme-proactive:")
                and native_id.split(":", 4)[-1] == message_id
            )
        return (
            row["type"] == "event_msg"
            and payload.get("type") in {"task_complete", "turn_aborted"}
            and payload.get("turn_id") == turn_id
        )

    def close(self):
        """Release the local worker lease after the Codex process has stopped."""
        if self._lease is not None:
            self._lease.close()
            self._lease = None
