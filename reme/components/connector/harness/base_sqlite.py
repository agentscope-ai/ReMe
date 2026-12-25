"""Read committed SQLite rows from configured Harness directories, including live WAL data."""

from abc import abstractmethod
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path

from ....utils.concurrency import complete_in_thread
from .base import BaseHarnessWatcher
from .journal import SessionBatch
from .sessions import encode


@contextmanager
def snapshot(root, relative):
    import sqlite3

    path = root / relative
    if not path.is_relative_to(root) or path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Expected a regular database under the configured root")
    if any(path.with_name(path.name + suffix).is_symlink() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("Unexpected SQLite sidecar link")
    # Release the read transaction before workspace I/O. Immutable mode would miss live WAL rows.
    before = path.stat()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
        db.row_factory = sqlite3.Row
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 20 << 20)
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("BEGIN")
        db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
        if path.stat().st_ino != before.st_ino:
            raise ValueError("Database changed while opening snapshot")
        yield db, before.st_ino


class BaseSQLiteWatcher(BaseHarnessWatcher):
    """Each database supplies an indexed session tail and an ordered range query."""

    pattern: str
    sessions_sql: str
    records_sql: str
    last_message_sql: str
    message_key: str
    max_sessions = 256
    max_records = 1024
    max_bytes = 32 << 20

    def session_id(self, path, native_id):
        return native_id

    @abstractmethod
    def decode(self, row):
        """Return the record and its decoded byte cost."""

    def _mark(self, db, native_id, pos):
        row = db.execute(self.records_sql, (native_id, pos, 1)).fetchone()
        if row is None or row["position"] != pos:
            return None
        record, _ = self.decode(row)
        value = dict(record)
        return [pos, value.get(self.message_key), sha256(encode(value)).hexdigest()]

    def _marks(self, db, native_id, end):
        # A trailing tool event can disappear independently of the conversation.
        # Retain at most two message fingerprints, without the excluded text.
        marks = {}
        for role in ("user", "assistant"):
            pos = db.execute(self.last_message_sql, (native_id, end, role)).fetchone()[0]
            if pos is not None:
                marks[role] = self._mark(db, native_id, pos)
        return marks

    def _boundary(self, db, native_id, anchor, tail):
        boundary = -1
        for role, mark in sorted(anchor["marks"].items(), key=lambda item: item[1][0]):
            pos, uid, _ = mark
            current = self._mark(db, native_id, pos)
            if current != mark:
                replaced = anchor["file"] != tail["file"]
                if current is None and not replaced and tail["position"] < pos:
                    return tail["position"]
                if current and current[1] == uid and (uid or not replaced or role != "user"):
                    raise ValueError("Conflicting message identity")
                break
            boundary = pos
        return boundary

    def _scan(self):
        sources, errors = {}, {}
        for path in sorted(self._root.glob(self.pattern)):
            relative = path.relative_to(self._root).as_posix()
            try:
                with snapshot(self._root, relative) as (db, identity):
                    initial = self.journal.needs_baseline or self.journal.baseline.get(relative, {}) is None
                    sessions = {}
                    for sid, pos, stamp in db.execute(self.sessions_sql):
                        tail = {"file": identity, "position": pos, "stamp": stamp}
                        if initial:
                            try:
                                tail["marks"] = self._marks(db, sid, pos)
                            except Exception as exc:
                                tail["marks"] = None
                                errors[relative] = exc
                        sessions[self.session_id(relative, sid)] = sid, tail
                    sources[relative] = sessions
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
            valid = False
            if anchor and anchor["file"] == identity:
                row = db.execute(self.records_sql, (native_id, anchor["position"], 1)).fetchone()
                valid = row is not None and (row["position"], row["stamp"]) == (anchor["position"], anchor["stamp"])
            start = previous["position"] + 1 if previous and valid else 0
            boundary = baseline["position"] if baseline else -1
            verified = -1
            if anchor and anchor["marks"] is not None:
                verified = self._boundary(db, native_id, anchor, tail)
                if not valid:
                    boundary = verified
            elif anchor and not valid:
                raise ValueError("Cannot verify SQLite history")
            for row in db.execute(self.records_sql, (native_id, start, remaining)):
                record, cost = self.decode(row)
                if size + cost > budget:
                    if not records and budget == self.max_bytes:
                        raise ValueError("Oversized session record")
                    break
                records.append((row["position"], record))
                size += cost
                cursor = {"file": identity, "position": row["position"], "stamp": row["stamp"]}
            if records:
                # A restart during a paged replay must still exclude the rest of the verified turn.
                if cursor["position"] < verified:
                    cursor["marks"] = {k: m for k, m in anchor["marks"].items() if m[0] <= verified}
                else:
                    cursor["marks"] = self._marks(db, native_id, cursor["position"])
        if not records:
            return None, 0
        return SessionBatch(key, path, previous, cursor, records, boundary, reset=bool(previous and not valid)), size

    async def _poll(self, scope):
        sources, errors = await complete_in_thread(self._scan)
        await self._baseline(scope, sources, errors)
        journal = self.journal
        pending = {
            key: (path, native_id, tail)
            for path, sessions in sources.items()
            for key, (native_id, tail) in sessions.items()
            if not (known := journal.cursors.get(key) or journal.baseline.get(path, {}).get(key))
            or known["marks"] is None
            or any(known[field] != tail[field] for field in ("file", "position", "stamp"))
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
