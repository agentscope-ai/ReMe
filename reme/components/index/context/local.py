"""List current memory summaries without opening session transcripts or project bindings."""

from collections import Counter

from ....core.registry import R
from ....schema.context import CONTEXT_TYPES, SUMMARY, summary_identity
from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError
from ..markdown import starts_frontmatter
from ..source import STALE_SOURCE_ERRORS, matches_source
from .base import BaseContextIndex


def page(items, request):
    start = (request.page - 1) * request.limit
    rows = items[start : start + request.limit]
    return {
        "items": [row.copy() for row in rows],
        "total": len(items),
        "page": request.page,
        "total_pages": (len(items) + request.limit - 1) // request.limit,
        "range": [start + 1, start + len(rows)] if rows else [0, 0],
    }


@R.register("local")
class LocalContextIndex(BaseContextIndex):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config = self.app_context.app_config
        self.project({}, replace=True)

    @property
    def header(self):
        return {**super().header, "summary_format": 1}

    def accepts(self, path):
        return path.name == SUMMARY and super().accepts(path) and summary_identity(self.config, path) is not None

    def make_record(self, path, blob):
        # Keep the version even for an empty entry so reconciliation can skip it.
        return {
            "path": path.relative,
            "version": blob.version,
            "mtime": blob.mtime.timestamp() if blob.mtime else 0,
            "summary": "" if blob.offset or starts_frontmatter(blob.body) else blob.body.strip(),
        }

    def prepare_record(self, row):
        if row is None or not row["summary"]:
            return None
        path = RemePath.from_relative(row["path"])
        if not self.accepts(path) or not isinstance(row["summary"], str):
            raise ValueError("Invalid summary record")
        kind, fields = summary_identity(self.config, path)
        item = {**fields, "path": str(path.parent), "summary": row["summary"]}
        order = (-row["mtime"] if kind == "session" else 0, path.parts)
        return kind, (order, path, item)

    def project(self, updates, *, replace):
        if replace:
            self.entries = {kind: {} for kind in CONTEXT_TYPES}
        for path, entry in updates.items():
            if entry is None:
                for group in self.entries.values():
                    group.pop(path, None)
            else:
                kind, record = entry
                self.entries[kind][path] = record
        self.revision = object()

    async def _live(self, files, path):
        source = self.sources[str(path)]
        try:
            if source.pending_checksum or source.version is None:
                if source.version and matches_source(source, await files.read_blob(path)):
                    return True
            elif (await files.stat(path)).version == source.version:
                return True
        except FileSystemError as exc:
            if exc.code not in STALE_SOURCE_ERRORS:
                raise
        self.enqueue_path(path)
        return False

    async def query(self, request, scope):
        revision = self.revision
        results = {}
        remaining = self.file_system.limits.max_total_read_bytes
        filters = request.model_dump(include={"harness", "session_id", "project_name", "agent_name"}, exclude_none=True)
        async with self.file_system.files(scope=scope) as files:
            for kind in [request.type] if request.type else CONTEXT_TYPES:
                rows = []
                for _, path, item in sorted(self.entries[kind].values()):
                    if not scope.allows(path) or any(item.get(k) != v for k, v in filters.items()):
                        continue
                    if await self._live(files, path):
                        rows.append(item)
                    if revision is not self.revision:
                        raise FileSystemError("file_conflict", "Context index changed during query")
                if request.group_by:
                    counts = Counter(item["harness"] for item in rows)
                    rows = [{"harness": name, "session_count": count} for name, count in counts.items()]
                results[kind] = page(rows, request)
                if not request.group_by:
                    remaining -= sum(len(row["summary"].encode()) for row in results[kind]["items"])
                    if remaining < 0:
                        raise FileSystemError(
                            "limit_exceeded", "Summaries exceed max_total_read_bytes. Reduce limit or narrow filters."
                        )
        return results
