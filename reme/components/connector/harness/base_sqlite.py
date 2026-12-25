"""Read committed SQLite rows from configured Harness directories, including live WAL data."""

from abc import abstractmethod
from contextlib import closing, contextmanager
from pathlib import Path

from ....utils.concurrency import complete_in_thread
from .base import BaseHarnessAgentWatcher
from .journal import SessionBatch


@contextmanager
def snapshot(root, relative):
    import sqlite3

    path = root / relative
    if not path.is_relative_to(root) or path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Expected a regular database under the configured root")
    if any(path.with_name(path.name + suffix).is_symlink() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("Unexpected SQLite sidecar link")
    # Release the read transaction before workspace I/O. Immutable mode would miss live WAL rows.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
        db.row_factory = sqlite3.Row
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 20 << 20)
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("BEGIN")
        yield db, path.stat().st_ino


class BaseSQLiteWatcher(BaseHarnessAgentWatcher):
    """Each database supplies an indexed session tail and an ordered range query."""

    pattern: str
    sessions_sql: str
    records_sql: str
    max_sessions = 256
    max_records = 1024
    max_bytes = 32 << 20

    def session_id(self, path, native_id):
        return native_id

    @abstractmethod
    def decode(self, row):
        """Return the record and its decoded byte cost."""

    def _scan(self):
        sources, errors = {}, {}
        for path in sorted(self._root.glob(self.pattern)):
            relative = path.relative_to(self._root).as_posix()
            try:
                with snapshot(self._root, relative) as (db, identity):
                    sources[relative] = {
                        self.session_id(relative, sid): (sid, {"file": identity, "position": pos, "stamp": stamp})
                        for sid, pos, stamp in db.execute(self.sessions_sql)
                    }
            except Exception as exc:
                errors[relative] = exc
        return sources, errors

    async def _restore(self, scope):
        self._root = Path(self.journal.root)
        self._after = ""
        for key, path in self.journal.paths.items():
            self._discard_boundary(path, key)

    def _discard_boundary(self, path, key):
        sessions = self.journal.baseline.get(path)
        if sessions:
            sessions.pop(key, None)
            if not sessions:
                del self.journal.baseline[path]

    async def _baseline(self, scope, sources, errors):
        # A broken agent must neither postpone other agents' boundaries nor
        # import its own history when it first becomes readable.
        journal = self.journal
        initial = journal.needs_baseline
        pending = {path for path, sessions in journal.baseline.items() if sessions is None}
        if not initial and not pending.intersection(sources):
            return
        baseline = dict.fromkeys(errors) if initial else journal.baseline.copy()
        for path, sessions in sources.items():
            if initial or path in pending:
                if sessions:
                    baseline[path] = {key: tail for key, (_, tail) in sessions.items()}
                else:
                    baseline.pop(path, None)
        await journal.save_baseline(scope, baseline)

    def _read(self, key, path, native_id, tail, remaining, budget):
        previous = self.journal.cursors.get(key)
        baseline = self.journal.baseline.get(path, {}).get(key)
        anchor = previous or baseline
        records = []
        size = 0
        with snapshot(self._root, path) as (db, identity):
            if identity != tail["file"]:
                raise ValueError("Database changed during scan")
            # A replaced database or a missing anchor invalidates parser state.
            if anchor and anchor["file"] == identity:
                row = db.execute(self.records_sql, (native_id, anchor["position"], 1)).fetchone()
                if row is None or (row["position"], row["stamp"]) != (anchor["position"], anchor["stamp"]):
                    anchor = None
            else:
                anchor = None
            start = previous["position"] + 1 if previous and anchor else 0
            boundary = baseline["position"] if baseline and anchor else -1
            for row in db.execute(self.records_sql, (native_id, start, remaining)):
                record, cost = self.decode(row)
                if size + cost > budget:
                    if not records and budget == self.max_bytes:
                        raise ValueError("Oversized session record")
                    break
                records.append((row["position"], record))
                size += cost
                cursor = {"file": identity, "position": row["position"], "stamp": row["stamp"]}
        if not records:
            return None, 0
        return SessionBatch(key, path, previous, cursor, records, boundary, reset=bool(previous and not anchor)), size

    async def _poll(self, scope):
        sources, errors = await complete_in_thread(self._scan)
        await self._baseline(scope, sources, errors)
        journal = self.journal
        pending = {
            key: (path, native_id, tail)
            for path, sessions in sources.items()
            for key, (native_id, tail) in sessions.items()
            if tail != (journal.cursors.get(key) or journal.baseline.get(path, {}).get(key))
        }
        # Give the first deferred session a fresh budget on the next pass.
        order = sorted(pending, key=lambda key: (key <= self._after, key))
        remaining, budget = self.max_records, self.max_bytes
        more = len(order) > self.max_sessions
        files = set()
        for key in order[: self.max_sessions]:
            if not remaining or not budget:
                more = True
                break
            path, native_id, tail = pending[key]
            try:
                page, size = await complete_in_thread(self._read, key, path, native_id, tail, remaining, budget)
                if page is None:
                    more = True
                    break
                remaining -= len(page.records)
                budget -= size
                more |= page.cursor["position"] < tail["position"]
                await journal.commit(scope, page)
                self._discard_boundary(path, key)
                files.add(path)
            except Exception as exc:
                errors[path] = exc
            self._after = key
        for path, exc in errors.items():
            self.logger.warning(f"Paused {path}: {type(exc).__name__}: {exc}")
        return {"files": len(files), "failed_files": len(errors), "has_more": more}
