"""An in-memory, bounded subscription for rebuildable file indexes."""

import asyncio
from abc import abstractmethod
from functools import cached_property
from typing import NamedTuple

from pydantic import Field

from reme.app import Application, Ref, Settings
from reme.app.utils.concurrency import finish_cleanup
from reme.core.component import BaseComponent
from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError

from ... import CallScope, FileSystem
from ...documents.markdown import FRONTMATTER_PARSER
from .snapshot import InvalidSnapshot, SnapshotStore, bucket_for, encode
from .source import (
    UNCHANGED,
    DocumentError,
    SourceBatch,
    is_stale_source,
    matches_source,
    read_candidate,
)


class IndexSettings(Settings):
    source_dirs: list[str] = Field(default_factory=list)
    pending_limit: int = Field(default=8192, gt=0, strict=True)


class BaseIndex(BaseComponent):
    """Own the change queue and retry state for one derived index."""

    file_system = Ref(FileSystem)
    change_kinds = frozenset({"content", "move", "remove", "metadata"})

    settings_model = IndexSettings

    @cached_property
    def source_dirs(self):
        resolve = self.workspace_dirs.workspace_path if self.app else RemePath.parse
        roots = sorted(set(map(resolve, self.settings.source_dirs)))
        return tuple(path for path in roots if not any(path != root and path.is_within(root) for root in roots))

    @cached_property
    def source_scope(self):
        return CallScope(read_paths=self.source_dirs)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pending_limit = self.settings.pending_limit
        self._pending = {}
        self._needs_rebuild = False
        self._consumer = asyncio.Lock()
        self._unsubscribe = None
        self._needs_reconcile = False

    async def _start_sources(self):
        if self.source_snapshot_valid or self.snapshot.change_token is None:
            await self.snapshot.sweep()
        if self.source_dirs:
            self._unsubscribe = self.file_system.subscribe(
                kinds=self.change_kinds, source_dirs=self.source_dirs, enqueue=self.enqueue
            )

    def _stop_sources(self):
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
        self._needs_reconcile = False

    def enqueue(self, change):
        self.file_system.source_epoch += 1
        if isinstance(self.app, Application):
            self.app.events.publish("index.changes")
        if change.subtree:
            self._needs_reconcile = True
            return
        try:
            for path in change.paths:
                self.enqueue_path(path)
        except Exception:
            self._request_rebuild()
            raise

    def enqueue_path(self, path):
        if not self.accepts(path):
            return
        self._pending[path] = None
        if len(self._pending) > self.pending_limit:
            # Bound the notification queue. A source scan can recover the delta
            # without tokenizing the entire workspace on a burst of writes.
            self._pending.clear()
            self._needs_reconcile = True

    @property
    def excluded_dirs(self):
        return self.file_system.derived_dirs

    def accepts(self, path):
        return (
            path.name.lower().endswith(".md")
            and any(path.is_within(root) for root in self.source_dirs)
            and not any(path.is_within(excluded) for excluded in self.excluded_dirs)
        )

    @abstractmethod
    async def _publish_sources(self, paths, *, rebuild: bool):
        """Publish the supplied paths as a full snapshot or an incremental change."""

    async def _sources(self):
        # One session per directory keeps cursors bounded and releases IO resources.
        directories = [root for root in self.source_dirs if not any(root.is_within(e) for e in self.excluded_dirs)]
        while directories:
            root = directories.pop()
            async with self.file_system.files(scope=self.source_scope) as files:
                seen = 0
                try:
                    async for info in files.iterdir(root, maintenance=True, skip_unsupported=True):
                        seen += 1
                        if info.kind == "directory":
                            if not any(info.path.is_within(excluded) for excluded in self.excluded_dirs):
                                directories.append(info.path)
                        elif BaseIndex.accepts(self, info.path):
                            yield info
                except FileSystemError as exc:
                    if seen or root not in self.source_dirs:
                        raise
                    if exc.code not in {"not_found", "not_directory"}:
                        raise
                    # Never infer an empty root from an interrupted listing.
                    current = await files.exists(root)
                    if current is not None and current.kind != "file":
                        raise
            await asyncio.sleep(0)

    async def _changed_paths(self):
        """Return source changes, or None when the snapshot needs a full rebuild."""
        if not self.source_snapshot_valid:
            return None
        inventory = await self._batch.inventory(self._sources)
        unseen = await asyncio.to_thread(set, self.sources)
        changes = {}
        for i, (path, token) in enumerate(inventory.items()):
            if not self.accepts(path):
                continue
            key = str(path)
            unseen.discard(key)
            known = self.sources.get(key)
            if known is None or token is None or known.change_token != token:
                changes[path] = None
            if i % 128 == 0:
                await asyncio.sleep(0)
        for i, key in enumerate(unseen):
            if i % 128 == 0:
                await asyncio.sleep(0)
            path = RemePath.parse(key)
            if not self.accepts(path):
                return None
            changes[path] = None
        return changes

    async def _read_source(self, path, previous):
        """Return a document to publish, UNCHANGED to keep the entry, or None to remove it."""
        async with self.file_system.files(scope=self.source_scope) as files:
            try:
                return await self._batch.read(files, path, previous)
            except DocumentError as exc:
                self.logger.warning(f"Cannot parse {path} ({exc}), retrying on reconciliation")
            except FileSystemError as exc:
                if exc.code == "file_conflict":
                    # A replacement snapshot has no old entry to keep. Abort and retry the batch.
                    if previous is None:
                        raise
                    self.enqueue_path(path)
                    return UNCHANGED
                # A per-file size violation belongs to that document. A shared
                # budget failure says nothing about whether it is still indexable.
                oversized = exc.code == "limit_exceeded" and exc.details.get("limit") == "max_file_bytes"
                if exc.code == "invalid_encoding" or oversized:
                    self.logger.warning(f"Cannot index {path} ({exc.code}), retrying on reconciliation")
                elif is_stale_source(exc):
                    self._batch.discard(path)
                else:
                    raise
            return None

    def _request_rebuild(self):
        self._needs_rebuild = True

    async def refresh(self, *, batches=None):
        """Publish queued changes. Leave a busy index for the next tick."""
        if self._consumer.locked():
            return
        async with self._consumer:
            await self._apply_pending(batches)

    async def reconcile(self, *, batches=None):
        """Check sources and publish repairs under the same lock."""
        if not self.source_dirs:
            return
        async with self._consumer:
            self._needs_reconcile = True
            await self._apply_pending(batches)

    async def rebuild(self):
        """Replace the entire snapshot from configured source files."""
        if not self.source_dirs:
            raise ValueError("source rebuild requires source_dirs")
        async with self._consumer:
            self._request_rebuild()
            await self._apply_pending()

    async def _apply_pending(self, batches=None):
        if not (self._pending or self._needs_reconcile or self._needs_rebuild):
            return
        scan = self._needs_reconcile or self._needs_rebuild
        # Context filters the shared Markdown inventory to summaries before reading.
        key = (self.file_system, self.file_system.source_epoch, self.source_scope, tuple(self.excluded_dirs), scan)
        self._batch = SourceBatch() if batches is None else batches.setdefault(key, SourceBatch(shared=True))
        try:
            await self._apply_batch()
        finally:
            self._batch = None

    async def _apply_batch(self):
        rebuild, self._needs_rebuild = self._needs_rebuild, False
        reconcile, self._needs_reconcile = self._needs_reconcile, False
        try:
            if rebuild or reconcile:
                # A shared inventory can predate an external edit. Leave queued paths
                # for a fresh check even when refresh runs the initial build.
                paths = None if rebuild else await self._changed_paths()
                if paths is None:
                    rebuild = True
                    paths = [p for p in await self._batch.inventory(self._sources) if self.accepts(p)]
            else:
                paths, self._pending = self._pending, {}
            if paths or rebuild:
                await self._publish_sources(paths, rebuild=rebuild)
        except BaseException:
            if rebuild:
                self._request_rebuild()
            elif reconcile:
                self._needs_reconcile = True
            else:
                for path in paths:
                    self.enqueue_path(path)
            raise


class SourceState(NamedTuple):
    change_token: str | None
    content_hash: str
    byte_count: int
    mtime_ns: int | None


class RecordIndex(BaseIndex):
    """Publish per-file JSONL records one changed bucket at a time."""

    snapshot_kind: str

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.groups = {}
        self.sources: dict[str, SourceState] = {}
        self.source_snapshot_valid = False

    @property
    def header(self):
        return {"frontmatter_parser": FRONTMATTER_PARSER, "source_dirs": list(map(str, self.source_dirs))}

    @abstractmethod
    def make_record(self, path, blob):
        """Return one serializable record for this file."""

    def update_record(self, path, blob, previous):
        return self.make_record(path, blob)

    @abstractmethod
    def prepare_record(self, row):
        """Convert a persisted row or removal to a query entry off the event loop."""

    @abstractmethod
    def project(self, updates, *, replace):
        """Apply prepared entries without yielding to concurrent readers."""

    def scoped_sources(self, names, *, scope):
        """Resolve authorized paths to their indexed sources."""
        for name in names:
            path = RemePath.from_relative(name)
            if scope.allows(path) and (source := self.sources.get(str(path))):
                yield path, source

    async def live_paths(self, names, *, scope):
        # Capture one generation before I/O and drop records replaced during the checks.
        selected = list(self.scoped_sources(names, scope=scope))
        visible = []
        async with self.file_system.files(scope=scope) as files:
            for path, source in selected:
                if await self.source_is_current(files, path, source):
                    visible.append((path, source))
        return [path for path, source in visible if self.sources.get(str(path)) is source]

    async def source_is_current(self, files, path, source: SourceState):
        """Verify a query result and queue stale sources for the next refresh."""
        try:
            info = await files.stat(path)
            if info.kind == "file" and info.change_token is not None and info.change_token == source.change_token:
                return True
            blob = await read_candidate(files, path, source, info=info)
            if blob is not None and matches_source(source, blob):
                return True
        except FileSystemError as exc:
            if not is_stale_source(exc):
                raise
        self.enqueue_path(path)
        return False

    def record_path(self, record):
        return record["path"]

    async def _start(self):
        self.snapshot = SnapshotStore(self.file_system, self.snapshot_kind, self.name, self.header)
        for _ in range(3):
            groups, rows = {}, {}
            try:
                buckets = await self.snapshot.read_head()
                for bucket, pages in (buckets or {}).items():
                    group = groups[bucket] = {}
                    async for row in self.snapshot.read_rows(pages):
                        uri = str(RemePath.from_relative(self.record_path(row)))
                        if bucket_for(uri) != bucket or uri in group:
                            raise InvalidSnapshot("invalid record bucket or duplicate path")
                        group[uri] = rows[uri] = row
                if await self.snapshot.current_token() != self.snapshot.change_token:
                    continue
                if buckets is not None:
                    await self._install(groups, rows, replace=True)
                    self.snapshot.buckets = buckets
            except (KeyError, ValueError, TypeError, FileSystemError) as exc:
                if isinstance(exc, FileSystemError):
                    if exc.code == "file_conflict":
                        continue
                    if exc.code != "invalid_path":
                        raise
                if self.snapshot.change_token != await self.snapshot.current_token():
                    continue
                self.logger.warning(f"Rebuilding invalid {self.snapshot_kind} snapshot: {exc}")
            break
        else:
            raise FileSystemError("file_conflict", "snapshot changed repeatedly during restore")
        if self.source_dirs and not self.source_snapshot_valid:
            self._request_rebuild()
        await self._start_sources()

    def _prepare(self, changes):
        states, updates = {}, {}
        for key, row in changes.items():
            if row is not None:
                states[key] = SourceState(row["change_token"], row["content_hash"], row["byte_count"], row["mtime_ns"])
                if not isinstance(row["content_hash"], str) or len(row["content_hash"]) != 64:
                    raise InvalidSnapshot("invalid source hash")
            updates[RemePath.parse(key).relative] = self.prepare_record(row)
        return states, updates

    async def _install(self, groups, changes, *, replace):
        states, updates = await asyncio.to_thread(self._prepare, changes) if changes else ({}, {})
        self.project(updates, replace=replace)
        if replace:
            self.groups, self.sources = {}, {}
        for bucket, group in groups.items():
            if group:
                self.groups[bucket] = group
            else:
                self.groups.pop(bucket, None)
        for key in changes.keys() - states.keys():
            self.sources.pop(key, None)
        self.sources.update(states)
        self.source_snapshot_valid = True

    async def _close(self):
        self._stop_sources()
        await self._install({}, {}, replace=True)
        self.source_snapshot_valid = False
        self._pending.clear()

    async def _publish_sources(self, paths, *, rebuild):
        async with self.snapshot.writer:
            await self._publish(paths, replace=rebuild)

    async def clear(self):
        async with self._consumer:
            await self._publish_sources((), rebuild=True)

    async def _publish(self, paths, *, replace):
        groups, changes = {}, {}
        for path in paths:
            key = str(path)
            previous = None if replace else self.sources.get(key)
            blob = await self._read_source(path, previous)
            if blob is UNCHANGED:
                continue
            bucket = bucket_for(key)
            row = None
            if blob is not None:
                try:
                    if previous:
                        row = await asyncio.to_thread(self.update_record, path, blob, self.groups[bucket][key])
                    else:
                        row = await asyncio.to_thread(self.make_record, path, blob)
                    row.update(
                        change_token=blob.change_token,
                        content_hash=blob.content_hash,
                        byte_count=blob.byte_count,
                        mtime_ns=blob.mtime_ns,
                    )
                except (ValueError, TypeError, AttributeError, IndexError, RecursionError, OverflowError) as exc:
                    # Only isolate per-document processing. Storage and commit errors must still propagate.
                    row = None
                    self.logger.warning(f"Skipping {path} in {self.snapshot_kind} ({type(exc).__name__})")
            if row is None and previous is None:
                continue
            if bucket not in groups:
                groups[bucket] = {} if replace else self.groups.get(bucket, {}).copy()
            if row is None:
                groups[bucket].pop(key, None)
            else:
                groups[bucket][key] = row
            changes[key] = row
        if not replace and not changes:
            return
        pages = {}
        for bucket, group in groups.items():
            rows = (encode(group[key]) + b"\n" for key in sorted(group))
            pages[bucket] = await self.snapshot.stage(rows) if group else None

        async def commit():
            try:
                await self.snapshot.publish(pages, replace=replace)
            except FileSystemError as exc:
                if exc.code in {"file_conflict", "already_exists", "not_found"}:
                    self.snapshot.change_token = await self.snapshot.current_token()
                    self._request_rebuild()
                raise
            await self._install(groups, changes, replace=replace)

        await finish_cleanup(commit())
