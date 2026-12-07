"""Discover and safely remove expired resource trees without catalog state."""

import os
import shutil
import stat
from contextlib import ExitStack
from datetime import date
from pathlib import Path

from pydantic import TypeAdapter

from .workspace_files import WorkspaceFiles
from .resource_handoff import UPLOAD_HANDOFF_FILENAME
from ...schema.agent_inbox import NotificationRef
from ...schema.event import Event
from ...schema.resource_cleanup import ResourceCleanupPolicy
from ...schema.resource_delivery import ResourceDeliveryReceipt, ResourceUploadHandoff

_INBOX_REFERENCE = TypeAdapter(Event | NotificationRef)


def resource_date(name: str) -> date | None:
    """Only a canonical calendar date starts a temporary resource tree."""
    try:
        day = date.fromisoformat(name)
    except ValueError:
        return None
    return day if day.isoformat() == name else None


def resource_source(root: Path, target: Path) -> Path:
    """Use the same source lock for publication and retention cleanup."""
    parts = target.relative_to(root).parts
    return root / parts[0] if parts and resource_date(parts[0]) is None else root


def resource_sources(root: Path) -> list[Path]:
    """Discover source roots without traversing directory links."""
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if not path.is_symlink()
        and path.is_dir()
        and not path.name.startswith(".")
        and resource_date(path.name) is None
    )


class ResourceCleanup:
    """One cleanup invocation; all durable facts remain in workspace files."""

    def __init__(
        self,
        files: WorkspaceFiles,
        root: Path,
        agent_root: Path,
        today: date,
        policy: ResourceCleanupPolicy,
        sources: list[Path] | None = None,
    ):
        self.files = files
        self.root = files.checked(root)
        if self.root == files.workspace:
            raise ValueError("resource_dir must be a workspace subdirectory")
        self.agent_root = files.checked(agent_root)
        self.today = today
        self.policy = policy
        self.sources = {path.name for path in sources} if sources is not None else None
        self.protected: dict[Path, str] = {}
        self.result = {"deleted_paths": [], "skipped_paths": {}, "errors": {}}

    def _protect(self, paths, reason):
        for relative in Event.validate_paths(paths):
            path = self.files.workspace / relative
            if path.is_relative_to(self.root) or self.root.is_relative_to(path):
                self.protected[self.files.checked(path)] = reason

    def _pending(self, value):
        """A Harness checkpoint can reference both a trace and its projection."""
        if not isinstance(value, dict):
            raise ValueError("pending.json must contain a collection checkpoint object")
        resource = value.get("resource")
        if resource is not None and not isinstance(resource, dict):
            raise ValueError("pending resource must contain a resource object")
        if isinstance(resource, dict):
            path = resource["path"]
            self._protect([path], "pending collection")
            if stage := value.get("stage"):
                if Path(stage).name != stage or not stage.startswith(".harness-"):
                    raise ValueError("Invalid pending resource staging directory")
                self._protect([(Path(path).parent / stage).as_posix()], "pending collection")
        for key in ("trace", "dialogue"):
            if value.get(key) is not None:
                if not isinstance(value[key], dict):
                    raise ValueError(f"pending {key} must contain a resource checkpoint")
                self._pending(value[key])

    def _read_protected(self):
        """Read every admission, including disabled Runtimes and claimed events."""
        try:
            agents = sorted(self.agent_root.iterdir())
        except FileNotFoundError:
            agents = []
        for agent in agents:
            if agent.is_symlink():
                raise ValueError("Runtime directories must not contain symlinks")
            if not agent.is_dir():
                continue
            for row in self.files.iter_jsonl(agent / "inbox/inbox_unread.jsonl"):
                item = _INBOX_REFERENCE.validate_python(row["item"])
                if isinstance(item, Event):
                    self._protect(item.paths, "pending event")
        for directory, subdirs, names in os.walk(self.root, followlinks=False, onerror=self._read_error):
            parent = self.files.checked(Path(directory))
            subdirs[:] = [name for name in subdirs if not (parent / name).is_symlink()]
            subdirs[:] = [name for name in subdirs if not name.startswith(".")]
            state_directory = not any(resource_date(part) for part in parent.relative_to(self.root).parts)
            if state_directory and "pending.json" in names:
                checkpoint = self.files.read_json(parent / "pending.json", None)
                if not isinstance(checkpoint, dict) or not {"resource", "trace", "dialogue"}.intersection(checkpoint):
                    raise ValueError("pending.json must identify a resource collection checkpoint")
                self._pending(checkpoint)
            if ".delivery.json" in names:
                delivery = ResourceDeliveryReceipt.model_validate(self.files.read_json(parent / ".delivery.json", None))
                if delivery.pending:
                    self.protected[parent] = "pending delivery"
            if UPLOAD_HANDOFF_FILENAME in names:
                upload = ResourceUploadHandoff.model_validate(
                    self.files.read_json(parent / UPLOAD_HANDOFF_FILENAME, None),
                )
                if self.files.path(upload.resource_dir) != self.root:
                    raise ValueError("Upload handoff belongs to a different resource root")
                if any(upload.pending.values()):
                    self.protected[parent] = "pending uploaded event"

    def _validate_overrides(self):
        for directory in self.policy.overrides:
            path = self.files.checked(self.root / directory)
            # A policy boundary must never split an immutable resource package.
            for parent in (path, *path.parents):
                if parent == self.root:
                    break
                if (parent / "metadata.json").is_file():
                    raise ValueError("overrides must select directories above resource packages")

    def run(self) -> dict:
        """Validate all reference state before the first deletion; fail closed on corruption."""
        self._validate_overrides()
        if not self.root.exists():
            return self.result
        self._read_protected()
        if not shutil.rmtree.avoids_symlink_attacks:
            raise RuntimeError("resource cleanup requires symlink-resistant directory deletion")
        with ExitStack() as stack:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            root_fd = os.open(self.files.workspace, flags)
            stack.callback(os.close, root_fd)
            for part in self.root.relative_to(self.files.workspace).parts:
                root_fd = os.open(part, flags, dir_fd=root_fd)
                stack.callback(os.close, root_fd)
            for name in sorted(os.listdir(root_fd)):
                # Sources created after lock discovery are handled on the next pass.
                if self.sources is not None and resource_date(name) is None and name not in self.sources:
                    continue
                self._visit(root_fd, name, Path(name), None)
        return self.result

    @staticmethod
    def _read_error(error):
        """An incomplete reference scan can never authorize filesystem deletion."""
        raise error

    def _visit(self, parent_fd, name, relative, day):
        try:
            self._clean(parent_fd, name, relative, day)
        except OSError as exc:
            self.result["errors"][self._workspace_relative(relative)] = str(exc)

    def _workspace_relative(self, relative):
        return (self.root / relative).relative_to(self.files.workspace).as_posix()

    def _clean(self, parent_fd, name, relative, day):
        mode = os.stat(name, dir_fd=parent_fd, follow_symlinks=False).st_mode
        is_dir = stat.S_ISDIR(mode)
        if stat.S_ISLNK(mode) or name.startswith(".") and day is None:
            return
        day = day or (resource_date(name) if is_dir else None)
        path = self.root / relative
        expired = day is not None and (self.today - day).days >= self.policy.days_for(relative.as_posix())
        below = any(Path(key).is_relative_to(relative) and Path(key) != relative for key in self.policy.overrides)
        references = {
            ref: reason
            for ref, reason in self.protected.items()
            if ref.is_relative_to(path) or path.is_relative_to(ref)
        }
        package = is_dir and self._has_manifest(parent_fd, name)
        pinned = any(path.is_relative_to(ref) for ref in references)
        if references and (package or pinned):
            if expired:
                self.result["skipped_paths"][self._workspace_relative(relative)] = next(iter(references.values()))
            return
        if expired and not references and not below:
            if is_dir:
                shutil.rmtree(name, dir_fd=parent_fd)
            else:
                os.unlink(name, dir_fd=parent_fd)
            self.result["deleted_paths"].append(self._workspace_relative(relative))
            return
        if not is_dir or package or day is not None and not expired and not below:
            return
        child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            for child in sorted(os.listdir(child_fd)):
                self._visit(child_fd, child, relative / child, day)
            empty = not os.listdir(child_fd)
        finally:
            os.close(child_fd)
        if empty and expired:
            os.rmdir(name, dir_fd=parent_fd)
            self.result["deleted_paths"].append(self._workspace_relative(relative))

    @staticmethod
    def _has_manifest(parent_fd, name):
        child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            return "metadata.json" in os.listdir(child_fd)
        finally:
            os.close(child_fd)
