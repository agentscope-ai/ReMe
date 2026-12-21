"""Join immutable overview and activity records without indexing message bodies."""

import json
from collections import defaultdict
from types import SimpleNamespace

import yaml

from ....core.registry import R
from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError
from ...context_agent import overviews
from ..markdown import editable_frontmatter
from ..source import STALE_SOURCE_ERRORS, UNCHANGED
from .base import BaseContextIndex


def page(items, request):
    start = (request.page - 1) * request.limit
    rows = items[start : start + request.limit]
    return {
        "items": rows,
        "total": len(items),
        "page": request.page,
        "total_pages": (len(items) + request.limit - 1) // request.limit,
        "range": [start + 1, start + len(rows)] if rows else [0, 0],
    }


@R.register("local")
class LocalContextIndex(BaseContextIndex):
    def __init__(self, *, context_agent="auto-project", **kwargs):
        from ...context_agent.project import ProjectContextAgent

        config = kwargs["app_context"].app_config
        self.config = config
        self.resource = RemePath.from_relative(config.resource_dir)
        self.memory = RemePath.from_relative(config.auto_memory_dir)
        self.projects = RemePath.from_relative(config.project_dir)
        roots = kwargs.pop("source_dirs", ())
        super().__init__(source_dirs=[*roots, self.resource], **kwargs)
        self.context_agent = self.bind(context_agent, ProjectContextAgent, optional=False)
        self._projects_version = None
        self.project({}, replace=True)

    def accepts(self, path):
        if path.is_within(self.resource):
            return path.parent.parent == self.resource and path.name.endswith(".session.json")
        return super().accepts(path) and overviews.identity(self.config, path) is not None

    async def _read_source(self, path, previous):
        async with self.file_system.files(scope=self.source_scope) as files:
            try:
                blob = await files.read_blob(path, if_changed_since=previous.version if previous else None)
            except FileSystemError as exc:
                if exc.code == "not_found":
                    return None
                raise
        if blob is None:
            return UNCHANGED
        return SimpleNamespace(data=blob.data, version=blob.version, mtime=blob.mtime, pending_checksum=None)

    def make_record(self, path, blob):
        row = {"path": path.relative, "version": blob.version}
        if path.is_within(self.resource):
            info = json.loads(blob.data)
            if not isinstance(info, dict) or not isinstance(info.get("directories"), list):
                raise ValueError("Invalid session activity record")
            return dict(
                row,
                kind="session",
                visible=bool(info.get("version") or info.get("activity") or info.get("last_message")),
                key=[path.parent.name, path.name.removesuffix(".session.json")],
                directories=overviews.directories(info["directories"] if info.get("version") else []),
                activity=info.get("activity") or info.get("last_message") or 0,
            )
        try:
            fields, _ = editable_frontmatter(blob.data.decode())
        except yaml.YAMLError as exc:
            raise ValueError("Invalid Markdown header") from exc
        expected = overviews.identity(self.config, path)
        overviews.validate(fields, expected)
        if "session_id" in expected:
            kind, key = "session", [expected["harness"], expected["session_id"]]
        elif "project_name" in expected:
            kind, key = "project", [expected["project_name"]]
        else:
            kind, key = "global", ["global"]
        return dict(
            row,
            kind=kind,
            key=key,
            description=fields.get("description", ""),
            directories=overviews.directories(fields.get("working_directories", [])),
        )

    def prepare_record(self, row):
        if row and not self.accepts(RemePath.from_relative(row["path"])):
            raise ValueError("Unexpected context source")
        return row

    def project(self, updates, *, replace):
        """Join changed note/activity pairs and update just their project memberships."""
        if replace:
            self.entries = {"global": {}, "project": {}, "session": {}}
            self.by_path = {}
            self.memberships = {}
            self.by_harness, self.by_session_id, self.by_project = (defaultdict(set) for _ in range(3))

        changed = set()
        for path, row in updates.items():
            if old := self.by_path.pop(path, None):
                kind, key, side = old
                entry = self.entries[kind][key]
                del entry[side]
                if not entry:
                    del self.entries[kind][key]
                if kind == "session":
                    changed.add(key)
            if row and row.get("visible", True):
                kind, key = row["kind"], tuple(row["key"])
                side = "note" if "description" in row else "source"
                self.by_path[path] = kind, key, side
                self.entries[kind].setdefault(key, {})[side] = row
                if kind == "session":
                    changed.add(key)

        if not self.memberships and changed:
            self._projects_version = self.context_agent.projects_version
        for key in changed:
            if previous := self.memberships.pop(key, None):
                for mapping, value in self._postings(key, previous[1]):
                    members = mapping[value]
                    members.remove(key)
                    if not members:
                        del mapping[value]
            if entry := self.entries["session"].get(key):
                dirs = overviews.directories(
                    [*entry.get("note", {}).get("directories", []), *entry.get("source", {}).get("directories", [])]
                )
                names = self.context_agent.project_names(dirs)
                self.memberships[key] = dirs, names
                for mapping, value in self._postings(key, names):
                    mapping[value].add(key)

        self.revision = object()

    def _postings(self, key, names):
        yield self.by_harness, key[0]
        yield self.by_session_id, key[1]
        for name in names:
            yield self.by_project, name

    async def _live(self, files, entry):
        for row in tuple(entry.values()):
            path = RemePath.from_relative(row["path"])
            try:
                if row["version"] and (await files.stat(path)).version == row["version"]:
                    continue
            except FileSystemError as exc:
                if exc.code not in STALE_SOURCE_ERRORS:
                    raise
            self.enqueue_path(path)
            return False
        return True

    def _candidates(self, request):
        filters = [
            mapping.get(value, set())
            for mapping, value in (
                (self.by_harness, request.harness),
                (self.by_session_id, request.session_id),
                (self.by_project, request.project_name),
            )
            if value
        ]
        if request.harness and request.session_id:
            key = (request.harness, request.session_id)
            return [key] if key in self.entries["session"] and all(key in f for f in filters) else []
        sessions = self.entries["session"]
        candidates = set.intersection(*filters) if filters else sessions.keys()
        return sorted(candidates, key=lambda k: (-sessions[k].get("source", {}).get("activity", 0), k))

    def _visible(self, kind, key, entry, request, scope):
        note = entry.get("note", {})
        path = RemePath.from_relative(note["path"]) if note else self.memory.join((*key, "OVERVIEW.md"))
        direct = scope.allows(path)
        description = note.get("description")
        item = {"description": description or "待整理", "origin_path": str(path) if description else None}
        if kind != "session":
            if not direct or request.project_name and key[0] != request.project_name:
                return None
            item["topic_name" if kind == "global" else "project_name"] = key[0]
        else:
            dirs, names = self.memberships[key]
            if not direct and not any(scope.allows(self.projects.child(name)) for name in names):
                return None
            item.update(harness=key[0], session_id=key[1])
            if dirs:
                item["working_directories"] = list(dirs)
            if names:
                item["project_names"] = list(names)
        return item

    async def query(self, request, scope):
        # Bindings can change without a note or activity file changing.
        version = self.context_agent.projects_version
        if version != self._projects_version:
            self.by_project.clear()
            for key, (dirs, _) in self.memberships.items():
                names = self.context_agent.project_names(dirs)
                self.memberships[key] = dirs, names
                for name in names:
                    self.by_project[name].add(key)
            self._projects_version = version
        revision = self.revision
        results = {}
        async with self.file_system.files(scope=self.source_scope) as files:
            for kind in [request.type] if request.type else self.entries:
                table = self.entries[kind]
                keys = self._candidates(request) if kind == "session" else sorted(table)
                items = []
                for key in keys:
                    entry = table[key]
                    visible = self._visible(kind, key, entry, request, scope)
                    if visible and await self._live(files, entry):
                        items.append(visible)
                    if revision is not self.revision or version != self.context_agent.projects_version:
                        raise FileSystemError("file_conflict", "Context index changed during query")
                if request.group_by:
                    counts = {}
                    for item in items:
                        name = item["harness"]
                        counts[name] = counts.get(name, 0) + 1
                    items = [{"harness": h, "session_count": n} for h, n in counts.items()]
                results[kind] = page(items, request)
        return results
