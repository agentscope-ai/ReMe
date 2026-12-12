"""An in-memory, bounded subscription for rebuildable file indexes."""

import asyncio
import time
from abc import abstractmethod
from contextlib import suppress
from types import SimpleNamespace

from ...core.component import BaseComponent
from ...schema.file_path import RemePath
from ...schema.file_system_error import FileSystemError
from ...utils.concurrency import finish_cleanup
from ..file_system import BaseFileSystem, CallScope, FileSystem
from .snapshot import InvalidSnapshot, SnapshotStore, bucket_for, encode
from .source import SourceReader


class BaseIndex(BaseComponent):
    """Own the change queue, refresh timer and retry state for one derived index."""

    rebuild_on_dependency_change = True
    change_kinds = frozenset({"content", "move", "remove"})

    def __init__(
        self,
        *,
        file_system="default",
        source_dirs=(),
        pending_limit=8192,
        refresh_interval_seconds=10,
        refresh_offset_seconds=0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.file_system = self.bind(
            file_system,
            BaseFileSystem,
            default_factory=FileSystem if file_system == "default" else None,
            optional=False,
        )
        if pending_limit <= 0:
            raise ValueError("pending_limit must be positive")
        roots = sorted(set(map(RemePath.parse, source_dirs)))
        self.source_dirs = tuple(
            path for path in roots if not any(path != root and path.is_within(root) for root in roots)
        )
        self.source_scope = CallScope(read_paths=self.source_dirs)
        self.pending_limit = pending_limit
        self._pending = {}
        self._needs_rebuild = False
        self._consumer = asyncio.Lock()
        self._unsubscribe = None
        if refresh_interval_seconds <= 0 or not 0 <= refresh_offset_seconds < refresh_interval_seconds:
            raise ValueError("invalid index refresh interval or offset")
        self.interval = refresh_interval_seconds
        self.offset = refresh_offset_seconds
        self._task = None
        self._needs_reconcile = True

    async def _start_refresh(self):
        if self.source_snapshot_valid or self.snapshot.version is None:
            await self.snapshot.sweep()
        self.source_reader = SourceReader.shared(self.file_system)
        if self.source_dirs:
            self._subscribe()
            self._task = asyncio.create_task(self._refresh_loop(), name=f"index-{self.name}")

    async def _refresh_loop(self):
        while True:
            await asyncio.sleep(self.interval - ((time.time() - self.offset) % self.interval))
            try:
                await self.flush_pending()
            except Exception:
                self.logger.exception(f"Could not refresh {self.component_type}:{self.name}")

    async def _stop_refresh(self):
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def _subscribe(self):
        if self.source_dirs:
            self._unsubscribe = self.file_system.subscribe(
                kinds=self.change_kinds, source_dirs=self.source_dirs, enqueue=self.enqueue
            )

    def enqueue(self, change):
        if change.kind == "reconcile":
            self._needs_reconcile = True
            return
        if change.subtree:
            if change.kind != "remove":
                self._needs_reconcile = True
            elif any(
                str(path) not in self.sources
                and any(key.startswith(str(path).rstrip("/") + "/") for key in self.sources)
                for path in change.paths
            ):
                self._needs_reconcile = True
        try:
            for path in change.paths:
                self.enqueue_path(path)
        except Exception:
            self.request_rebuild()
            raise

    def enqueue_path(self, path):
        if self._needs_rebuild:
            return
        if not self.accepts(path):
            return
        self._pending[path] = None
        if len(self._pending) > self.pending_limit:
            self.request_rebuild()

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
    async def update_paths(self, paths):
        """Publish changes for a batch of source paths."""

    @abstractmethod
    async def rebuild_from_source(self):
        """Build and publish an index from all source files."""

    async def _sources(self):
        # One session per directory keeps cursors bounded and releases IO resources.
        directories = [root for root in self.source_dirs if not any(root.is_within(e) for e in self.excluded_dirs)]
        while directories:
            root = directories.pop()
            children = []
            async with self.file_system.files(scope=self.source_scope) as files:
                seen = False
                try:
                    async for info in files.iterdir(root, maintenance=True):
                        seen = True
                        if info.kind == "directory":
                            if not any(info.path.is_within(excluded) for excluded in self.excluded_dirs):
                                directories.append(info.path)
                        elif self.accepts(info.path):
                            children.append(info)
                except FileSystemError as exc:
                    if seen or root not in self.source_dirs:
                        raise
                    if exc.code == "not_directory":
                        continue
                    if exc.code != "not_found" or await files.exists(root):
                        raise
            for offset, info in enumerate(children):
                if offset % 128 == 0:
                    await asyncio.sleep(0)
                yield info
            await asyncio.sleep(0)

    async def reconcile(self):
        async with self._consumer:
            self._needs_reconcile = False
            if self._needs_rebuild:
                return
            if not self.source_snapshot_valid:
                self.request_rebuild()
                return
            unseen = await asyncio.to_thread(set, self.sources)
            async for info in self._sources():
                key = str(info.path)
                unseen.discard(key)
                known = self.sources.get(key)
                if known is None or info.version is None or known.version != info.version:
                    self.enqueue_path(info.path)
                    if self._needs_rebuild:
                        return
            for i, key in enumerate(unseen):
                # Also purge entries removed from the configured source roots.
                path = RemePath.parse(key)
                if self.accepts(path):
                    self.enqueue_path(path)
                else:
                    self.request_rebuild()
                    break
                if i % 128 == 0:
                    await asyncio.sleep(0)

    def request_rebuild(self):
        self._pending.clear()
        self._needs_rebuild = True

    async def flush_pending(self):
        if self._needs_reconcile:
            try:
                await self.reconcile()
            except BaseException:
                self._needs_reconcile = True
                raise
        async with self._consumer:
            if self._needs_rebuild or self._pending:
                await self._refresh(rebuild=self._needs_rebuild)

    async def rebuild(self):
        async with self._consumer:
            await self._refresh(rebuild=True)

    async def _refresh(self, *, rebuild):
        batch, self._pending = self._pending, {}
        self._needs_rebuild = False
        try:
            if rebuild:
                await self.rebuild_from_source()
            else:
                await self.update_paths(batch)
        except BaseException:
            if rebuild:
                self.request_rebuild()
            else:
                for path in batch:
                    self.enqueue_path(path)
            raise


class RecordIndex(BaseIndex):
    """Publish per-file JSONL records one changed bucket at a time."""

    snapshot_kind: str

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.groups = {}
        self.sources = {}
        self.source_snapshot_valid = False

    @property
    def header(self):
        return {"format": 1, "source_dirs": list(map(str, self.source_dirs))}

    @abstractmethod
    def make_record(self, path, blob):
        """Return one serializable record for this file."""

    @abstractmethod
    def project(self, changes, *, replace):
        """Build and atomically install the query view from verified records."""

    def record_path(self, record):
        return record["path"]

    async def _start(self):
        self.snapshot = SnapshotStore(self.file_system, self.snapshot_kind, self.name, "v1", self.header)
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
                if await self.snapshot.current_version() != self.snapshot.version:
                    continue
                if buckets is not None:
                    self._install(groups, rows, replace=True)
                    self.snapshot.buckets = buckets
            except (KeyError, ValueError, TypeError, FileSystemError) as exc:
                if isinstance(exc, FileSystemError):
                    if exc.code == "file_conflict":
                        continue
                    if exc.code != "invalid_path":
                        raise
                if self.snapshot.version != await self.snapshot.current_version():
                    continue
                self.logger.warning(f"Rebuilding invalid {self.snapshot_kind} snapshot: {exc}")
            break
        else:
            raise FileSystemError("file_conflict", "snapshot changed repeatedly during restore")
        self._needs_reconcile = True
        await self._start_refresh()

    def _install(self, groups, changes, *, replace):
        versions = {key: SimpleNamespace(version=row["version"]) for key, row in changes.items() if row is not None}
        self.project({RemePath.parse(key).relative: row for key, row in changes.items()}, replace=replace)
        if replace:
            self.groups, self.sources = {}, {}
        for bucket, group in groups.items():
            if group:
                self.groups[bucket] = group
            else:
                self.groups.pop(bucket, None)
        for key in changes.keys() - versions.keys():
            self.sources.pop(key, None)
        self.sources.update(versions)
        self.source_snapshot_valid = True

    async def _close(self):
        await self._stop_refresh()
        self.source_reader = None
        self._install({}, {}, replace=True)
        self.source_snapshot_valid = False
        self._pending.clear()

    async def update_paths(self, paths):
        async with self.snapshot.writer:
            await self._publish(paths, replace=False)

    async def rebuild_from_source(self):
        async with self.snapshot.writer:
            await self._publish([info.path async for info in self._sources()], replace=True)

    async def clear(self):
        async with self._consumer, self.snapshot.writer:
            await self._publish((), replace=True)

    async def _publish(self, paths, *, replace):
        groups, changes = {}, {}
        for path in paths:
            key = str(path)
            previous = None if replace else self.sources.get(key)
            async with self.file_system.files(scope=self.source_scope) as files:
                try:
                    blob = await self.source_reader.read(files, path, previous and previous.version)
                except FileSystemError as exc:
                    if exc.code not in {"not_found", "is_directory", "not_directory"}:
                        raise
                    if previous is None:
                        continue
                    row = None
                else:
                    if blob is None:
                        continue
                    row = await asyncio.to_thread(self.make_record, path, blob)
            bucket = bucket_for(key)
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
                    self.snapshot.version = await self.snapshot.current_version()
                    self.request_rebuild()
                raise
            self._install(groups, changes, replace=replace)

        await finish_cleanup(commit())
