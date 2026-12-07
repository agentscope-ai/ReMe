"""File-native project memory and recoverable Todo/Idea publication."""

from hashlib import sha256
import json

from ...schema import Idea, Todo
from ...schema.proactive_runtime import validate_agent_name
from ...constants import MAX_FILE_READ_BYTES
from .workspace_files import WorkspaceFiles

PROJECT_FILES = ("PROJECT.md", "todo.jsonl", "done.jsonl", "idea.jsonl")


def path_matches(directory, keywords):
    """Use source-machine directory text, independently of local path existence."""
    normalized = directory.replace("\\", "/").casefold()
    return not keywords or any(keyword.replace("\\", "/").casefold() in normalized for keyword in keywords)


def _fingerprint(text):
    return sha256(text.encode("utf-8")).hexdigest() if text is not None else None


class ProjectStore:
    """Read source files per operation; callers serialize writes under the project root lock."""

    def __init__(self, workspace, project_dir="project", metadata_dir="metadata", *, guard=None):
        self.files = WorkspaceFiles(workspace, max_file_bytes=MAX_FILE_READ_BYTES)
        self.root = self.files.path(project_dir)
        self.journal = self.files.path(f"{metadata_dir}/project/pending.json")
        self.guard = guard
        self.records = {"todo": {}, "idea": {}}
        self.locations = {}
        self.contents = {}
        self.versions = {}

    def checked(self, path):
        """Apply the invocation's existing workspace file permissions."""
        path = self.files.checked(path)
        if self.guard is not None:
            self.guard(path)
        return path

    def projects(self):
        """Discover empty projects too, rejecting ambiguous filesystem identities."""
        self.checked(self.root)
        names = {}
        for path in sorted(self.root.iterdir()) if self.root.exists() else []:
            self.checked(path)
            if not path.is_dir():
                continue
            name = validate_agent_name(path.name)
            if name.casefold() in names:
                raise ValueError("Project names must be unique ignoring case")
            names[name.casefold()] = name
        return list(names.values())

    def directory(self, project):
        """Resolve the stored spelling of a portable project name."""
        project = validate_agent_name(project)
        name = next((name for name in self.projects() if name.casefold() == project.casefold()), project)
        return self.checked(self.root / name)

    def initialize(self, project):
        """Only missing files receive empty contents; user memory is never reset."""
        root = self.directory(project)
        for name in PROJECT_FILES:
            path = self.checked(root / name)
            if not path.exists():
                self.files.write(path, "", create_only=True)
        return root

    def _read(self, path):
        try:
            return self.files.read(self.checked(path))
        except FileNotFoundError:
            return None

    def validate(self, path, text):
        """Validate every line and its placement before any publication."""
        if text and not text.endswith("\n"):
            raise ValueError(f"{path.name} contains an incomplete JSONL record")
        model = Idea if path.name == "idea.jsonl" else Todo
        records = {}
        for line, raw in enumerate((text or "").splitlines(), 1):
            try:
                value = json.loads(raw)
                if not isinstance(value, dict) or not value.get("id"):
                    raise ValueError("record requires an id")
                record = model.model_validate(value)
                if record.project != path.parent.name:
                    raise ValueError("record project differs from its directory")
                if record.id in records:
                    raise ValueError(f"duplicate record id: {record.id}")
                if isinstance(record, Todo):
                    closed = path.name == "done.jsonl"
                    if (record.status == "closed") != closed or (record.closed_at is not None) != closed:
                        raise ValueError("Todo state differs from its file")
                    if not closed and record.close_note is not None:
                        raise ValueError("An open Todo cannot have a closing note")
                    if any("time" not in item for item in value.get("progress", [])):
                        raise ValueError("progress requires its original timestamp")
                records[record.id] = record
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path.relative_to(self.files.workspace)}:{line}: {exc}") from exc
        return records

    def recover(self):
        """Finish an interrupted multi-file write only when source versions still match."""
        if not self.journal.exists():
            return
        changes = self.files.read_json(self.checked(self.journal), None)
        if not isinstance(changes, dict) or not changes:
            raise ValueError("Invalid project publication intent")
        targets = []
        for relative, change in changes.items():
            path = self.checked(self.files.path(relative))
            if (
                path.parent.parent != self.root
                or path.name not in PROJECT_FILES[1:]
                or not isinstance(change, dict)
                or set(change) != {"before", "after"}
            ):
                raise ValueError("Invalid project publication target")
            if not isinstance(change["after"], str) or (
                change["before"] is not None and not isinstance(change["before"], str)
            ):
                raise ValueError("Invalid project publication contents")
            validate_agent_name(path.parent.name)
            self.validate(path, change["after"])
            if _fingerprint(self._read(path)) not in {change["before"], _fingerprint(change["after"])}:
                raise ValueError(f"{relative} changed outside ReMe; pending operation retained")
            targets.append((path, change["after"]))
        for path, text in targets:
            self.files.write(path, text)
        self.files.remove(self.journal)

    def load(self):
        """Load current source records without creating projects or collections."""
        self.recover()
        self.records = {"todo": {}, "idea": {}}
        self.locations.clear()
        self.contents.clear()
        self.versions.clear()
        for project in self.projects():
            for name in PROJECT_FILES[1:]:
                path = self.checked(self.root / project / name)
                text = self._read(path)
                records = self.validate(path, text)
                self.contents[path] = records
                self.versions[path] = _fingerprint(text)
                kind = "idea" if name == "idea.jsonl" else "todo"
                for identifier, record in records.items():
                    if identifier in self.records[kind]:
                        raise ValueError(f"duplicate {kind} id across project files: {identifier}")
                    self.records[kind][identifier] = record
                    self.locations[kind, identifier] = path
        return self

    def get(self, kind, identifier):
        """Resolve stable identities across project directories and closed Todos."""
        if identifier not in self.records[kind]:
            raise ValueError(f"{kind} record not found: {identifier}")
        return self.records[kind][identifier]

    def put(self, record):
        """Replace a record or move it between project files as one recoverable operation."""
        root = self.initialize(record.project)
        record.project = root.name
        kind = "todo" if isinstance(record, Todo) else "idea"
        name = "idea.jsonl" if kind == "idea" else "done.jsonl" if record.closed_at else "todo.jsonl"
        target = self.checked(root / name)
        previous = self.locations.get((kind, record.id))
        changes = {}
        for path in sorted({previous, target} - {None}):
            current = self._read(path)
            before = self.versions.get(path, _fingerprint(""))
            if before is None and current == "":
                before = _fingerprint(current)
            if _fingerprint(current) != before:
                raise ValueError(f"{path.name} changed outside ReMe; reload before updating")
            records = dict(self.contents.get(path, {}))
            if path == target:
                records[record.id] = record
            else:
                records.pop(record.id)
            text = "".join(
                json.dumps(item.model_dump(mode="json", exclude_none=True), ensure_ascii=False, allow_nan=False) + "\n"
                for item in records.values()
            )
            self.validate(path, text)
            changes[path.relative_to(self.files.workspace).as_posix()] = {"before": before, "after": text}
        self.files.write_json(self.checked(self.journal), changes)
        self.recover()
