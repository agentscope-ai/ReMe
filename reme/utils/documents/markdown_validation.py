"""Shared, file-native checks for memory topics and proactive records."""

from hashlib import sha256
from pathlib import Path
from os.path import normpath
from urllib.parse import unquote, urlsplit

import yaml

from .markdown_parser import markdown_link_targets, split_frontmatter
from ...schema.proactive_agent import ProactiveRecordDecision
from ..files.workspace_files import WorkspaceFiles
from ..files.project_store import ProjectStore, PROJECT_FILES


class _UniqueLoader(yaml.SafeLoader):
    """Reject ambiguous duplicate metadata rather than keeping the last value."""

    def construct_mapping(self, node, deep=False):
        """Load mappings only when every metadata key is unambiguous."""
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        try:
            if len(set(keys)) != len(keys):
                raise ValueError("YAML frontmatter contains duplicate keys")
        except TypeError as exc:
            raise ValueError("YAML frontmatter keys must be scalar values") from exc
        return super().construct_mapping(node, deep=deep)


def parse_markdown(text):
    """Require a YAML mapping at the start and return metadata and Markdown body."""
    header, body = split_frontmatter(text)
    if header is None:
        raise ValueError("Markdown must start with closed YAML frontmatter")
    metadata = yaml.load("\n".join(header.splitlines()), Loader=_UniqueLoader)
    if not isinstance(metadata, dict):
        raise ValueError("YAML frontmatter must be an object")
    return metadata, "\n".join(body.splitlines()[1:])


def topic_metadata(text, path):
    """Read the same topic contract used by directory listing and final validation."""
    metadata, body = parse_markdown(text)
    if metadata.get("name") != Path(path).stem:
        raise ValueError("name must match the filename without .md")
    if not isinstance(metadata.get("description"), str) or not metadata["description"].strip():
        raise ValueError("description must be a nonempty string")
    if not body.strip():
        raise ValueError("An empty topic must be removed rather than saved")
    return metadata, body


class MarkdownRun:
    """Own one run's baseline; validation always reads current workspace files."""

    def __init__(
        self,
        files: WorkspaceFiles,
        root: Path,
        *,
        profile,
        record_path=None,
        link_root=None,
        resource_root=None,
    ):
        self.files = files
        self.root = files.checked(root)
        self.profile = profile
        self.record_path = record_path
        self.link_root = files.checked(link_root or root)
        self.resource_root = files.checked(resource_root) if resource_root is not None else files.path("resource")
        self.baseline = self._snapshot() if profile in {"digest", "project"} else {}
        self.last_report = None

    def _read(self, path):
        path = self.files.checked(path)
        if not path.is_relative_to(self.root):
            raise ValueError("Memory file escapes the bound category")
        before = self.files.version(path)
        text = self.files.read(path)
        if before != self.files.version(path):
            raise ValueError("File changed while it was being checked; retry")
        return text, sha256(text.encode()).hexdigest()

    def _memory_paths(self):
        paths = set(self.root.rglob("*.md"))
        if self.profile == "project":
            paths.update(self.root / name for name in PROJECT_FILES)
        return sorted(paths)

    def _snapshot(self):
        return {
            path.relative_to(self.files.workspace).as_posix(): self._read(path)[1]
            for path in self._memory_paths()
            if path.is_file()
        }

    def _target(self, path, target):
        url = urlsplit(target)
        if url.scheme in {"http", "https", "mailto", "data"} or url.netloc or not url.path:
            return None
        decoded = unquote(url.path)
        if url.scheme or Path(decoded).is_absolute() or "\\" in decoded:
            raise ValueError(f"Use a portable relative link: {target}")
        candidate = path.parent / decoded
        resolved = self.files.checked(Path(normpath(candidate)))
        if candidate.resolve() != resolved:
            raise ValueError(f"Local link must not traverse a symlink: {target}")
        if self.profile == "digest" and resolved.is_relative_to(self.resource_root):
            raise ValueError(
                f"Long-term memory cannot link to temporary resources: {target}. "
                "Keep essential evidence in the memory body or cite a durable source.",
            )
        return resolved

    @classmethod
    def _source_targets(cls, value):
        """Source metadata may contain Markdown links or plain relative paths."""
        if isinstance(value, dict):
            for item in value.values():
                yield from cls._source_targets(item)
        elif isinstance(value, list):
            for item in value:
                yield from cls._source_targets(item)
        elif isinstance(value, str):
            targets = markdown_link_targets(value)
            if targets:
                yield from targets
            elif value.startswith(("./", "../")) or (
                not any(character.isspace() for character in value) and ("/" in value or value.endswith(".md"))
            ):
                yield value

    def _links(self, path, body, metadata=None):
        errors = []
        targets = markdown_link_targets(body)
        for key in ("source", "sources", "references", "links", "evidence"):
            targets.update(self._source_targets((metadata or {}).get(key)))
        for target in sorted(targets):
            try:
                resolved = self._target(path, target)
                if resolved is not None and not resolved.exists():
                    raise ValueError(f"Local link target does not exist: {target}")
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
        return errors

    def check(self, *, allow_missing_record=False):
        """Return actionable diagnostics; no memory is modified by this checker."""
        errors, warnings, current = [], [], {}
        identifiers = set()
        memory = self.profile in {"digest", "project"}
        if memory:
            paths = self._memory_paths()
        else:
            paths = [self.record_path] if self.record_path.exists() or not allow_missing_record else []
        # Recheck the whole category so invalid output from a failed earlier run
        # cannot become an accepted baseline on retry or restart.
        for path in paths:
            relative = path.relative_to(self.files.workspace).as_posix()
            try:
                metadata = {}
                text, version = self._read(path)
                current[relative] = version
                if self.profile == "project" and path.suffix == ".jsonl":
                    records = ProjectStore(self.files.workspace).validate(path, text)
                    kind = "idea" if path.name == "idea.jsonl" else "todo"
                    if any((kind, identifier) in identifiers for identifier in records):
                        raise ValueError("Duplicate record id across project files")
                    identifiers.update((kind, identifier) for identifier in records)
                    body = ""
                elif self.profile == "project" and path == self.root / "PROJECT.md":
                    body = text
                elif memory:
                    metadata, body = topic_metadata(text, path)
                else:
                    metadata, body = parse_markdown(text)
                    decision = ProactiveRecordDecision.parse(metadata)
                    body += "\n" + decision.reminder_message
                errors.extend({"path": relative, "message": error} for error in self._links(path, body, metadata))
            except (OSError, ValueError, yaml.YAMLError) as exc:
                errors.append({"path": relative, "message": str(exc)})
        changed = [path for path, version in current.items() if self.baseline.get(path) != version]
        deleted = sorted(set(self.baseline) - current.keys())
        if deleted:
            self._deleted_references(deleted, errors, warnings)
        self.last_report = {
            "valid": not errors,
            "profile": self.profile,
            "changed_paths": changed,
            "deleted_paths": deleted,
            "versions": {path: current[path] for path in changed},
            "errors": errors,
            "warnings": warnings,
        }
        return self.last_report

    def _deleted_references(self, deleted, errors, warnings):
        removed = {self.files.path(path) for path in deleted}
        for path in sorted(self.link_root.rglob("*.md")):
            try:
                for target in markdown_link_targets(self.files.read(path)):
                    if self._target(path, target) in removed:
                        (errors if path.is_relative_to(self.root) else warnings).append(
                            {
                                "path": path.relative_to(self.files.workspace).as_posix(),
                                "message": f"Link refers to a deleted topic: {target}",
                            },
                        )
            except (OSError, ValueError) as exc:
                (errors if path.is_relative_to(self.root) else warnings).append(
                    {"path": path.relative_to(self.files.workspace).as_posix(), "message": str(exc)},
                )

    def require_valid(self, **kwargs):
        """The framework uses the same checks as the model-facing tool before ACK."""
        report = self.check(**kwargs)
        if not report["valid"]:
            raise ValueError(f"Markdown check failed: {report['errors']}")
        return report
