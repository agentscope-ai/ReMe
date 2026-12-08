"""Project-owned Notebook files with streaming archives and recoverable publication."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
from stat import S_ISDIR, S_ISREG, S_IMODE
import sys
from uuid import uuid4

from ...file_io import check_path_permission
from ....constants import MAX_FILE_READ_BYTES
from ....schema import Idea, Todo
from ....schema.notebook import normalize_project
from ....utils.files.file_sync import sync_directory, sync_file
from ....utils.files.workspace_files import WorkspaceFiles

PROJECT_FILES = ("todos.json", "ideas.json", "todos_archive.jsonl", "ideas_archive.jsonl")
_STAGE_NAME = re.compile(r"\.notebook-[0-9a-f]{32}\.tmp")
_DIGEST = re.compile(r"[0-9a-f]{64}")
# Extended access masks from Darwin's <sys/unistd.h>.
_DARWIN_ADD_FILE_OK = 1 << 10
_DARWIN_SEARCH_OK = 1 << 11
_DARWIN_DELETE_OK = 1 << 12
_DARWIN_ADD_SUBDIRECTORY_OK = 1 << 13


def encode(value):
    """Keep active collections readable and portable."""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def stored_record(record):
    """The directory owns the project; records contain only their own data."""
    return record.model_dump(mode="json", exclude_none=True, exclude={"project"})


class NotebookStore:
    """Request-scoped storage; callers hold the Notebook and affected path locks."""

    def __init__(self, workspace: Path, project_dir: str, allowed_paths=None):
        self.files = WorkspaceFiles(workspace)
        self.root = self.files.path(project_dir)
        self.allowed_paths = allowed_paths
        self.versions = {}
        self.empty_snapshot = False

    @property
    def journal(self):
        """One short-lived transaction can cover multiple projects and record kinds."""
        return self.files.checked(self.root / ".pending.json")

    def path(self, relative):
        """Resolve a fixed data file with both containment and request permissions."""
        self.spec(relative)
        path = self.files.checked(self.root / relative)
        if not self.can_access(path):
            raise PermissionError(f"no permission to access {path.relative_to(self.files.workspace)}")
        return path

    def can_access(self, path):
        """Apply the invocation scope before discovering or opening source files."""
        return check_path_permission(self.files.workspace, path, self.allowed_paths)

    @staticmethod
    def spec(relative):
        """Accept only the four source files directly inside a canonical project."""
        parts = Path(relative).parts
        if len(parts) != 2 or parts[1] not in PROJECT_FILES or normalize_project(parts[0]) != parts[0]:
            raise ValueError(f"invalid project data path: {relative!r}")
        project, filename = parts
        return project, Todo if filename.startswith("todos") else Idea, filename.endswith(".jsonl")

    @staticmethod
    def relative(kind, project, archived=False):
        """Use the same names for every project."""
        return f"{normalize_project(project)}/{kind}{'_archive.jsonl' if archived else '.json'}"

    def projects(self):
        """Directories are the project registry, including projects with no entries."""
        self.files.checked(self.root)
        if self.empty_snapshot or not self.root.exists():
            return []
        projects = []
        for path in sorted(self.root.iterdir()):
            if not any(self.can_access(path / filename) for filename in PROJECT_FILES):
                continue
            self.files.checked(path)
            if path.is_dir():
                if normalize_project(path.name) != path.name:
                    raise ValueError(f"project directory must use its normalized lowercase name: {path.name!r}")
                projects.append(path.name)
        return projects

    def lock_paths(self, project=None):
        """Include new destinations and interrupted transactions in shared file locks."""
        projects = set(self.projects())
        if project is not None:
            projects.add(normalize_project(project))
        paths = {
            self.root / name / filename
            for name in projects
            for filename in PROJECT_FILES
            if self.can_access(self.root / name / filename)
        }
        for change in self._changes():
            paths.add(self.root / change["path"])
        return sorted(paths)

    @contextmanager
    def lease(self, *, write=False):
        """Serialize processes without creating a workspace during an empty read."""
        self.files.checked(self.root)
        if not self.root.exists() and not write:
            self.empty_snapshot = True
            try:
                yield
            finally:
                self.empty_snapshot = False
            return
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.files.checked(self.root / ".lock")
        descriptor = os.open(
            lock,
            os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
            0o600,
        )
        try:
            if not S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError("Notebook lock must be a regular file")
            if os.name == "nt":
                import msvcrt

                if not os.fstat(descriptor).st_size:
                    os.write(descriptor, b"\0")
                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.recover()
            for path in self.root.glob(".notebook-*.tmp"):
                if _STAGE_NAME.fullmatch(path.name):
                    self.files.remove(path)
            yield
        finally:
            os.close(descriptor)

    def _changes(self):
        try:
            changes = json.loads(self.files.read(self.journal))
        except FileNotFoundError:
            return []
        if not isinstance(changes, list) or not changes or len(changes) > 8:
            raise ValueError("invalid Notebook transaction")
        paths, stages = set(), set()
        for change in changes:
            if not isinstance(change, dict) or set(change) != {"path", "stage", "before", "after"}:
                raise ValueError("invalid Notebook transaction")
            self.spec(change["path"])
            if change["before"] is not None and not _DIGEST.fullmatch(change["before"]):
                raise ValueError("invalid Notebook transaction")
            if (
                not _STAGE_NAME.fullmatch(change["stage"])
                or not _DIGEST.fullmatch(change["after"])
                or change["path"] in paths
                or change["stage"] in stages
            ):
                raise ValueError("invalid Notebook transaction")
            paths.add(change["path"])
            stages.add(change["stage"])
        return changes

    def _open(self, path, *, write=False):
        path = self.files.checked(path)
        flags = os.O_RDWR if write else os.O_RDONLY
        descriptor = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        if not S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)
            raise ValueError("Notebook source must be a regular file")
        return os.fdopen(descriptor, "rb+" if write else "rb")

    def _check_aliases(self, relatives):
        """Reject alternate project spellings and targets sharing a filesystem identity."""
        directories = {}
        with os.scandir(self.root) as entries:
            for entry in entries:
                info = os.stat(entry.path, follow_symlinks=False)
                if S_ISDIR(info.st_mode):
                    directories[info.st_dev, info.st_ino] = entry.name
        targets = {}
        for relative in relatives:
            path = self.path(relative)
            try:
                parent = path.parent.stat()
            except FileNotFoundError:
                continue
            name = directories.get((parent.st_dev, parent.st_ino))
            if name != path.parent.name:
                raise ValueError(f"project {path.parent.name!r} aliases another directory or changed outside ReMe")
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            identity = info.st_dev, info.st_ino
            if identity in targets:
                raise ValueError(f"Notebook targets alias the same file: {targets[identity]!r}, {relative!r}")
            targets[identity] = relative

    def _require_writable(self, path):
        """Check replacement access without changing user files or creating a transaction."""
        directory = path.parent
        while not directory.exists():
            directory = directory.parent
        mode = os.W_OK | os.X_OK
        if sys.platform == "darwin":
            mode = _DARWIN_SEARCH_OK | (
                _DARWIN_ADD_FILE_OK if directory == path.parent else _DARWIN_ADD_SUBDIRECTORY_OK
            )
        if not os.access(directory, mode):
            raise PermissionError(f"no permission to replace files in {directory}")
        try:
            with self._open(path, write=True):
                if sys.platform == "darwin" and not os.access(path, _DARWIN_DELETE_OK):
                    raise PermissionError(f"no permission to replace {path}")
        except FileNotFoundError:
            pass

    def fingerprint(self, path):
        """Hash arbitrarily long archives without buffering them."""
        try:
            handle = self._open(path)
        except FileNotFoundError:
            return None
        with handle:
            digest = hashlib.sha256()
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _validate(value, project, model, archived):
        if not isinstance(value, dict) or not value.get("id") or "project" in value:
            raise ValueError("Notebook records require an id; project is derived from the directory")
        record = model.model_validate({**value, "project": project})
        if isinstance(record, Todo) and any("time" not in note for note in value.get("progress", [])):
            raise ValueError("Todo progress requires a timestamp")
        closed = record.closed_at is not None
        if closed != archived or (isinstance(record, Todo) and (record.status == "closed") != closed):
            raise ValueError("Notebook record has inconsistent archive state")
        if isinstance(record, Todo) and not closed and record.close_note is not None:
            raise ValueError("Active Todo cannot have a closing note")
        return record

    def iter_file(self, relative, *, source=None):
        """Bound active arrays and individual JSONL lines, never the whole archive."""
        project, model, archived = self.spec(relative)
        path = self.path(relative) if source is None else self.files.checked(source)
        try:
            handle = self._open(path)
        except FileNotFoundError:
            if source is not None:
                raise
            self.versions[relative] = None
            return
        digest, seen = hashlib.sha256(), set()
        with handle:
            if archived:
                values = self._archive_values(handle, digest)
            else:
                raw = handle.read(MAX_FILE_READ_BYTES + 1)
                if len(raw) > MAX_FILE_READ_BYTES:
                    raise ValueError(f"{relative} exceeds the read limit")
                digest.update(raw)
                values = json.loads(raw)
                if not isinstance(values, list):
                    raise ValueError(f"{relative} must contain a JSON array")
            for value in values:
                record = self._validate(value, project, model, archived)
                if record.id in seen:
                    raise ValueError(f"duplicate record id in {relative}: {record.id}")
                seen.add(record.id)
                yield record
        if source is None:
            self.versions[relative] = digest.hexdigest()

    @staticmethod
    def _archive_values(handle, digest):
        while raw := handle.readline(MAX_FILE_READ_BYTES + 1):
            if len(raw) > MAX_FILE_READ_BYTES:
                raise ValueError("archive record exceeds the read limit")
            if not raw.endswith(b"\n"):
                raise ValueError("archive contains an incomplete JSONL record")
            digest.update(raw)
            yield json.loads(raw)

    def records(self, kind, *, scope="all", project=None):
        """Iterate only selected projects and scope, rejecting duplicate identities."""
        if self.empty_snapshot:
            return
        projects = self.projects() if project is None else [normalize_project(project)]
        seen = set()
        for name in projects:
            for archived in (False, True):
                if scope != "all" and archived != (scope == "archive"):
                    continue
                relative = self.relative(kind, name, archived)
                if project is None and not self.can_access(self.root / relative):
                    continue
                for record in self.iter_file(relative):
                    if record.id in seen:
                        raise ValueError(f"duplicate {kind} id across project files: {record.id}")
                    seen.add(record.id)
                    yield record

    def get(self, kind, identifier):
        """IDs survive project moves and archiving, so callers need no path hints."""
        found = None
        for record in self.records(kind):
            if record.id == identifier:
                found = record
        if found is None:
            raise ValueError(f"{kind} record not found: {identifier}")
        return found

    def _stage(self, relative, *, remove_id=None, record=None):
        path = self.path(relative)
        before = self.fingerprint(path)
        if relative in self.versions and before != self.versions[relative]:
            raise ValueError(f"{relative} changed outside ReMe; reload before updating")
        stage = self.files.checked(self.root / f".notebook-{uuid4().hex}.tmp")
        archived = relative.endswith(".jsonl")
        try:
            with stage.open("xb") as handle:
                os.chmod(stage, 0o600)
                values = []
                digest = hashlib.sha256()

                def write(value):
                    payload = (
                        json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n" if archived else encode(value)
                    ).encode("utf-8")
                    if len(payload) > MAX_FILE_READ_BYTES:
                        raise ValueError("Notebook update exceeds the read limit")
                    handle.write(payload)
                    digest.update(payload)

                for item in self.iter_file(relative):
                    if item.id == remove_id:
                        if record is None:
                            continue
                        item, record = record, None
                    if record is not None and item.id == record.id:
                        raise ValueError(f"duplicate record id: {record.id}")
                    if archived:
                        write(stored_record(item))
                    else:
                        values.append(stored_record(item))
                if record is not None:
                    if archived:
                        write(stored_record(record))
                    else:
                        values.append(stored_record(record))
                if not archived:
                    write(values)
                handle.flush()
                sync_file(handle.fileno())
            if self.fingerprint(path) != before:
                raise ValueError(f"{relative} changed outside ReMe; reload before updating")
            return {"path": relative, "stage": stage.name, "before": before, "after": digest.hexdigest()}
        except BaseException:
            stage.unlink(missing_ok=True)
            raise

    def put(self, kind, record, original=None):
        """Stage affected files and initialize authorized files in the destination project."""
        target = self.relative(kind, record.project, record.closed_at is not None)
        source = self.relative(kind, original.project, original.closed_at is not None) if original else None
        relatives = sorted({source, target} - {None})
        self._check_aliases(relatives)
        changes = []
        try:
            for relative in relatives:
                changes.append(
                    self._stage(
                        relative,
                        remove_id=original.id if original else None,
                        record=record if relative == target else None,
                    ),
                )
            for filename in PROJECT_FILES:
                relative = f"{record.project}/{filename}"
                if relative != target and self.can_access(self.root / relative) and not self.path(relative).exists():
                    changes.append(self._stage(relative))
            self._check_aliases(change["path"] for change in changes)
            for change in changes:
                if self.fingerprint(self.path(change["path"])) != change["before"]:
                    raise ValueError(f'{change["path"]} changed outside ReMe; reload before updating')
                if change["before"] != change["after"]:
                    self._require_writable(self.path(change["path"]))
            self.files.write_json(self.journal, changes)
            self.recover()
        finally:
            if not self.journal.exists():
                for change in changes:
                    stage = self.files.checked(self.root / change["stage"])
                    if stage.exists():
                        self.files.remove(stage)

    def _publish(self, change):
        """Replace one staged source; the journal makes cross-file moves recoverable."""
        target = self.path(change["path"])
        stage = self.files.checked(self.root / change["stage"])
        version = self.files.version(target)
        actual = self.fingerprint(target)
        if actual not in {change["before"], change["after"]} or self.files.version(target) != version:
            raise ValueError(f'{change["path"]} changed outside ReMe; pending operation retained')
        if actual == change["after"]:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        self.files.checked(target)
        if target.exists():
            with self._open(target, write=True) as handle:
                os.chmod(stage, S_IMODE(os.fstat(handle.fileno()).st_mode))
        if self.files.version(target) != version:
            raise ValueError(f'{change["path"]} changed outside ReMe; pending operation retained')
        os.replace(stage, target)
        sync_directory(target.parent)

    def recover(self):
        """Preflight every target before continuing an interrupted transaction."""
        changes = self._changes()
        if not changes:
            return
        self._check_aliases(change["path"] for change in changes)
        pending = []
        for change in changes:
            actual = self.fingerprint(self.path(change["path"]))
            if actual not in {change["before"], change["after"]}:
                raise ValueError(f'{change["path"]} changed outside ReMe; pending operation retained')
            if actual != change["after"]:
                self._require_writable(self.path(change["path"]))
                stage = self.files.checked(self.root / change["stage"])
                if self.fingerprint(stage) != change["after"]:
                    raise ValueError("Notebook transaction staging file is missing or changed")
                for _ in self.iter_file(change["path"], source=stage):
                    pass
                pending.append(change)
        for change in pending:
            self._publish(change)
        self.files.remove(self.journal)
        for change in changes:
            stage = self.files.checked(self.root / change["stage"])
            if stage.exists():
                self.files.remove(stage)
