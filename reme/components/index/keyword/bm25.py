"""A global Rust BM25 corpus with positional file postings and incremental checkpoints."""

import asyncio
from collections import defaultdict
from importlib.resources import files
from itertools import chain

from ....core.registry import R
from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError
from ....utils.concurrency import complete_in_thread, finish_cleanup
from ..markdown import FRONTMATTER_PARSER
from ..snapshot import InvalidSnapshot, bucket_for
from ..source import STALE_SOURCE_ERRORS, UNCHANGED, matches_source
from .base import BaseKeywordIndex
from .lines import RankedFile, Source, index_source, source_passages
from .snapshot import KeywordSnapshot, SourceTable

# The engine reports both per-document and corpus-wide limits. Only a malformed
# or oversized individual document can be skipped without losing a whole update.
_DOCUMENT_LIMITS = frozenset(
    {
        "document bytes",
        "decoded document bytes",
        "document tokens",
        "line number",
        "token bytes",
        "normalized token bytes",
    }
)


@R.register("bm25")
class BM25Index(BaseKeywordIndex):
    def __init__(
        self,
        *,
        tokenizer="regex",
        stopwords=None,
        k1=1.5,
        b=0.75,
        max_documents=1_000_000,
        window_lines=8,
        **kwargs,
    ):
        super().__init__(name=kwargs.pop("name", None) or "default", **kwargs)
        if tokenizer not in {"regex", "jieba"}:
            raise ValueError("tokenizer must be regex or jieba")
        if stopwords is not None and (
            not isinstance(stopwords, list) or not all(isinstance(word, str) for word in stopwords)
        ):
            raise ValueError("stopwords must be a list of words")
        self.tokenizer, self.stopwords = tokenizer, stopwords
        self.k1, self.b = k1, b
        if type(window_lines) is not int or not 1 <= window_lines <= 2**32 - 1:
            raise ValueError("window_lines must be a positive 32-bit integer")
        self.window_lines = window_lines
        self.max_documents = max_documents
        self.sources = SourceTable()
        self._count = 0
        self._prototype = None
        self._dirty = set()
        self._native = None
        self._writer = asyncio.Lock()
        self._gate = asyncio.Lock()
        self.source_snapshot_valid = False
        self._reload = False

    @property
    def document_ids(self):
        if self.source_dirs:
            return {uri for uri, record in self.sources.items() if record.indexed}
        return self.sources.keys()

    @property
    def n_docs(self):
        return self._count

    def is_indexable(self, text):
        return self._native.is_indexable(text)

    def _new_index(self):
        from reme_engine import RemeIndex

        if self._prototype is None:
            self._prototype = RemeIndex(**self._settings)
        return self._prototype.empty_like()

    async def _start(self):
        words = self.stopwords
        if words is None:
            words = (
                await asyncio.to_thread(files(__package__).joinpath("stopwords.txt").read_text, encoding="utf-8")
            ).splitlines()
        self._settings = dict(
            tokenizer=self.tokenizer,
            stopwords=words,
            k1=self.k1,
            b=self.b,
            split_identifiers=False,
            index_limits={"max_documents": self.max_documents, "max_results": self.max_documents},
        )
        settings = {**self._settings, "source_dirs": list(map(str, self.source_dirs))}
        if self.source_dirs:
            settings["source_format"] = "file-postings"
            settings["frontmatter_parser"] = FRONTMATTER_PARSER
        self.snapshot = KeywordSnapshot(self.file_system, "bm25", self.name, settings)
        await self.load()
        await self._start_sources()

    async def _close(self):
        self._stop_sources()
        try:
            if self.is_started:
                await self.dump()
        finally:
            async with self._writer, self._gate:
                if self._native is not None:
                    self._native.close()
                self._native = self._prototype = None
                self.sources, self._count = SourceTable(), 0
                self._pending.clear()
                self._dirty.clear()
                self.source_snapshot_valid = self._needs_rebuild = self._reload = False

    def _decode(self, bucket, records, postings, target):
        if not isinstance(records, dict) or any(bucket_for(key) != bucket for key in records):
            raise InvalidSnapshot("invalid bucket membership")
        group = {}
        for uri, raw in records.items():
            if self.source_dirs:
                path = RemePath.parse(uri)
                if not self.accepts(path) or str(path) != uri:
                    raise InvalidSnapshot("invalid source URI")
                version, total, offset, indexed, body_hash, checksum = raw
                if (
                    not isinstance(version, str)
                    or not isinstance(body_hash, str)
                    or len(body_hash) != 64
                    or (checksum is not None and (not isinstance(checksum, str) or len(checksum) != 64))
                    or type(total) is not int
                    or type(offset) is not int
                    or not 0 <= offset <= total
                    or type(indexed) is not bool
                    or indexed
                    and offset == total
                ):
                    raise InvalidSnapshot("invalid BM25 source record")
                group[uri] = Source(version, total, offset, indexed, body_hash, checksum)
            elif raw is None:
                group[uri] = None
            else:
                raise InvalidSnapshot("invalid document record")
        update = target.prepare_update([], [postings])
        keys = {uri for uri, record in group.items() if record is None or record.indexed}
        if keys != set(update.document_ids()):
            raise InvalidSnapshot("bucket records disagree with postings")
        target.apply_update(update)
        return group

    async def load(self):
        async with self._writer:
            previous = self.snapshot.version, self.snapshot.manifest_pages
            try:
                await self._load()
            except BaseException:
                self.snapshot.version, self.snapshot.manifest_pages = previous
                raise

    async def _load(self):
        for _ in range(3):
            if await self._restore():
                return
        raise FileSystemError("file_conflict", "BM25 manifest changed repeatedly during restore")

    async def _restore(self):
        from reme_engine import RemeEngineError

        target = await asyncio.to_thread(self._new_index)
        groups = {}
        try:
            buckets = await self.snapshot.read_head()
            for bucket, pages in (buckets or {}).items():
                records, postings = await self.snapshot.read_bucket(pages)
                groups[bucket] = await asyncio.to_thread(self._decode, bucket, records, postings, target)
            if self.snapshot.version != await self.snapshot.current_version():
                return False
        except (ValueError, TypeError, RemeEngineError, FileSystemError) as exc:
            if isinstance(exc, FileSystemError) and exc.code == "file_conflict":
                return False
            if isinstance(exc, FileSystemError) and exc.code != "invalid_path":
                raise
            if self.snapshot.version != await self.snapshot.current_version():
                return False
            if not self.source_dirs:
                raise InvalidSnapshot(f"cannot restore BM25 {self.snapshot.head}: {exc}") from exc
            self.logger.warning(f"BM25 requires a source rebuild: {exc}")
            target = await asyncio.to_thread(self._new_index)
            groups, buckets = {}, None
        self._native, self.sources, self._count = target, SourceTable(groups), target.stats().documents
        self.snapshot.buckets = buckets or {}
        self._dirty.clear()
        self.source_snapshot_valid = buckets is not None
        if self.source_dirs and buckets is None:
            self._request_rebuild()
        self._reload = False
        return True

    def _ready(self):
        if self.source_dirs and not self.source_snapshot_valid:
            raise FileSystemError("index_rebuilding", "BM25 is rebuilding from source files")

    async def retrieve(self, query, limit=3):
        async with self._gate:
            self._ready()
            return await self._rank(query, limit, None)

    async def retrieve_filtered(self, query, limit, document_ids):
        async with self._gate:
            self._ready()
            return await self._rank(query, limit, None if document_ids is None else list(document_ids))

    async def _rank(self, query, limit, allowed=None):
        if limit <= 0 or not self.n_docs or not query.strip():
            return {}
        hits = await complete_in_thread(
            self._native.search,
            query,
            min(limit, self.n_docs),
            allowed_documents=allowed,
            window_lines=self.window_lines if self.source_dirs else None,
        )
        return {hit.document: hit.score for hit in hits}

    async def score_documents(self, query, document_ids):
        return await self.retrieve_filtered(query, len(document_ids), list(document_ids))

    async def ranked_files(self, query, limit, *, scope, matches=None, source_versions=None, min_score=0.0):
        """Select files and capture their versions and strongest evidence in the same index generation."""
        if not self.source_dirs:
            raise ValueError("file search requires source_dirs")
        async with self._gate:
            self._ready()
            if limit <= 0 or not self.n_docs:
                return []
            native, sources, count = self._native, self.sources, self.n_docs

            def rank():
                allowed = None
                if source_versions is not None or matches or scope != self.source_scope:
                    candidates = (
                        sources.items()
                        if source_versions is None
                        else ((uri, sources.get(uri)) for uri in source_versions)
                    )
                    allowed = [
                        uri
                        for uri, record in candidates
                        if record is not None
                        and record.indexed
                        and scope.allows(uri)
                        and (
                            source_versions is None
                            or source_versions.get(uri) == (record.version, record.pending_checksum)
                        )
                        and (matches is None or matches(uri))
                    ]
                hits = native.search(
                    query,
                    min(limit, count),
                    allowed_documents=allowed,
                    window_lines=self.window_lines,
                    min_score=min_score,
                )
                rows = []
                for hit in hits:
                    source = sources[hit.document]
                    lines = tuple(n + source.body_offset for n in hit.lines)
                    rows.append(RankedFile(hit.document, hit.score, hit.coverage, source, lines, hit.lines_truncated))
                return rows

            return await complete_in_thread(rank)

    async def search_files(self, query, limit, *, scope=None, matches=None, context_lines=2):
        _, results = await self.search_passages(
            query, limit, scope=scope or self.source_scope, matches=matches, context_lines=context_lines
        )
        return results

    async def search_passages(self, query, limit, *, scope, context_lines, matches=None, source_versions=None):
        """Expand the ranking only when stale hits leave room for more live results."""
        if type(context_lines) is not int or context_lines < 0:
            raise ValueError("context_lines must be a nonnegative integer")
        results, seen = [], set()
        remaining = self.file_system.limits.max_output_bytes
        window = limit
        while len(results) < limit and remaining > 0:
            rows = await self.ranked_files(query, window, scope=scope, matches=matches, source_versions=source_versions)
            for row in rows:
                if row.path in seen:
                    continue
                seen.add(row.path)
                hit = await self._read_hit(row, scope, context_lines, remaining)
                if hit and hit.passages:
                    remaining -= sum(len(p.content.encode()) for p in hit.passages)
                    results.append(hit)
                    if not remaining or len(results) == limit:
                        break
            if len(rows) < window or window >= self.n_docs:
                break
            window = min(2 * window, self.n_docs)
        return len(seen), results

    async def _read_hit(self, row, scope, context_lines, remaining):
        try:
            async with self.file_system.files(scope=scope) as files:
                blob = await files.read_blob(row.path)
        except FileSystemError as exc:
            if exc.code not in STALE_SOURCE_ERRORS:
                raise
        else:
            if matches_source(row.source, blob):
                return await asyncio.to_thread(source_passages, row, blob, context_lines, remaining)
        self.enqueue_path(RemePath.parse(row.path))
        return None

    async def _publish_sources(self, paths, *, rebuild):
        async with self._writer, self.snapshot.writer:
            if self._reload:
                await self._load()
            by_bucket = defaultdict(list)
            for path in paths:
                by_bucket[bucket_for(str(path))].append(path)
            target = await asyncio.to_thread(self._new_index) if rebuild else self._native
            changes, removed, additions = {}, [], []
            groups = {}
            for bucket, members in by_bucket.items():
                previous = {} if rebuild else self.sources.groups.get(bucket, {})
                staged = await self._stage_files(bucket, members, previous)
                if staged is None:
                    continue
                group, postings, deleted_keys, new_postings = staged
                changes[bucket] = await self.snapshot.stage_bucket(group, postings) if group else None
                groups[bucket] = group
                if rebuild:
                    await asyncio.to_thread(lambda: target.apply_update(target.prepare_update([], [postings])))
                else:
                    removed.extend(deleted_keys)
                    if new_postings is not None:
                        additions.append(new_postings)
            if not rebuild and not changes:
                return
            async with self._gate:
                update = None
                if not rebuild and (removed or additions):
                    update = await complete_in_thread(target.prepare_update, removed, additions)
            await finish_cleanup(self._commit(target, update, changes, groups, rebuild))

    async def _stage_files(self, bucket, members, previous):
        from reme_engine import RemeEngineError

        delta = None
        updates, metadata = {}, {}
        for path in members:
            uri = str(path)
            record = previous.get(uri)
            blob = await self._read_source(path, record)
            if blob is UNCHANGED:
                continue
            if blob is None:
                if record is not None:
                    updates[uri] = None
                continue
            if blob.version is None:
                raise FileSystemError("unsupported_operation", "BM25 source needs version tokens")
            if record and record.body_hash == blob.body_hash:
                metadata[uri] = record._replace(
                    version=blob.version,
                    total=blob.lines,
                    body_offset=blob.offset,
                    pending_checksum=blob.pending_checksum,
                )
                continue
            if delta is None:
                delta = await asyncio.to_thread(self._new_index)
            try:
                updates[uri] = await asyncio.to_thread(index_source, delta, uri, blob)
            except RemeEngineError as exc:
                if exc.code != "LIMIT_EXCEEDED" or exc.details.get("resource") not in _DOCUMENT_LIMITS:
                    raise
                self.logger.warning(f"Skipping {path} in BM25 ({exc.message})")
                if record is not None:
                    updates[uri] = None
        if not updates:
            if not metadata:
                return None
            async with self._gate:
                postings = await complete_in_thread(self._export_group, bucket)
            return previous | metadata, postings, [], None
        if delta is None:
            delta = await asyncio.to_thread(self._new_index)
        # Only changed files enter the global posting lists. The on-disk bucket also carries its unchanged sources.
        group = {uri: record for uri, record in previous.items() if uri not in updates}
        group.update(metadata)
        kept = [uri for uri, record in group.items() if record.indexed]
        deleted = [uri for uri in updates if uri in previous and previous[uri].indexed]
        group.update((uri, record) for uri, record in updates.items() if record is not None)
        new_postings = await asyncio.to_thread(delta.export_bytes)
        postings = new_postings
        if kept:
            async with self._gate:
                unchanged = await complete_in_thread(self._native.export_documents, kept)

            def merge():
                delta.apply_update(delta.prepare_update([], [unchanged]))
                return delta.export_bytes()

            postings = await asyncio.to_thread(merge)
        return group, postings, deleted, new_postings

    def _export_group(self, bucket):
        keys = [uri for uri, record in self.sources.groups[bucket].items() if record is None or record.indexed]
        return self._native.export_documents(keys)

    async def _commit(self, target, update, changes, groups, rebuild):
        try:
            await self.snapshot.publish(changes, replace=rebuild)
        except FileSystemError as exc:
            if self.source_dirs and exc.code in {"file_conflict", "already_exists", "not_found"}:
                self._reload = True
                self._request_rebuild()
            raise
        async with self._gate:
            if update is not None:
                try:
                    await complete_in_thread(target.apply_update, update)
                except Exception:
                    self.source_snapshot_valid = False
                    self._reload = True
                    self._request_rebuild()
                    raise
            self.sources = SourceTable(groups) if rebuild else self.sources.replacing(groups)
            self._native, self._count = target, target.stats().documents
            self.source_snapshot_valid = True

    def _manual(self):
        if self.source_dirs:
            raise ValueError("file-backed BM25 is updated through its FileSystem")

    async def add_docs(self, docs_dict):
        await self._mutate_docs(docs_dict, ())

    async def delete_docs(self, doc_ids):
        await self._mutate_docs({}, doc_ids)

    async def _mutate_docs(self, docs, removed):
        self._manual()
        async with self._writer, self._gate:

            def change():
                for key in chain(docs, removed):
                    if key in docs:
                        self._native.upsert(key, docs[key])
                    elif not self._native.delete(key):
                        continue
                    bucket = bucket_for(key)
                    group = self.sources.groups.setdefault(bucket, {})
                    self._dirty.add(bucket)
                    if key in self._native:
                        group[key] = None
                    else:
                        group.pop(key, None)

            try:
                await finish_cleanup(asyncio.to_thread(change))
            finally:
                self._count = self._native.stats().documents

    async def dump(self):
        async with self._writer, self.snapshot.writer:
            if self._dirty:
                await finish_cleanup(self._dump())

    async def _dump(self):
        changes = {}
        for bucket in self._dirty:
            group = self.sources.groups[bucket]
            async with self._gate:
                postings = await complete_in_thread(self._export_group, bucket) if group else None
            changes[bucket] = await self.snapshot.stage_bucket(group, postings) if group else None
        await self.snapshot.publish(changes)
        self._dirty.clear()

    async def reset_index(self, docs_dict):
        self._manual()
        async with self._writer, self.snapshot.writer:

            def build():
                target = self._new_index()
                groups = defaultdict(dict)
                for key, text in docs_dict.items():
                    target.upsert(key, text)
                    if key in target:
                        groups[bucket_for(key)][key] = None
                return target, groups

            target, groups = await asyncio.to_thread(build)
            pages = {}
            for bucket, group in groups.items():
                postings = await asyncio.to_thread(target.export_documents, list(group))
                pages[bucket] = await self.snapshot.stage_bucket(group, postings)

            async def publish():
                await self._commit(target, None, pages, groups, True)
                self._dirty.clear()

            await finish_cleanup(publish())

    async def clear(self):
        async with self._consumer, self._writer, self.snapshot.writer, self._gate:
            await self.snapshot.clear()
            self._native = await asyncio.to_thread(self._new_index)
            self.sources, self._count = SourceTable(), 0
            self._dirty.clear()
            self.source_snapshot_valid = False
            if self.source_dirs:
                self._request_rebuild()
