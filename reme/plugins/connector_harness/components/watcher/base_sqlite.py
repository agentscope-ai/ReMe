"""Read committed SQLite rows from configured Harness directories, including live WAL data."""

from abc import abstractmethod
from contextlib import closing, contextmanager
from hashlib import sha256
from math import isfinite
from pathlib import Path

from reme.app.utils.concurrency import complete_in_thread

from ...sessions.transcript import encode
from .base import BaseHarnessWatcher, InvalidRecord
from .journal import InvalidTail, SessionBatch


def _text(raw):
    # sqlite3 otherwise aborts the whole result iterator on one corrupt TEXT value.
    try:
        return raw.decode()
    except UnicodeDecodeError:
        return InvalidRecord("invalid SQLite text")


def _stamp(value):
    return value if isinstance(value, (int, float)) and isfinite(value) else None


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
        db.text_factory = _text
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 20 << 20)
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("BEGIN")
        db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
        if path.stat().st_ino != before.st_ino:
            raise ValueError("Database changed while opening snapshot")
        yield db, before.st_ino


class SQLiteBatch(SessionBatch):
    def accept(self, progress, row, historical):
        # A client may append a previously skipped message under a new row
        # number. Check visible identities even after the source drops the old row.
        if not historical and row["message_id"] in self.cursor.get("excluded_ids", ()):
            raise ValueError("Reused historical SQLite message identity")
        return True


class BaseSQLiteWatcher(BaseHarnessWatcher):
    """Each database supplies an indexed session tail and an ordered range query."""

    pattern: str
    sessions_sql: str
    records_sql: str
    positions_sql: str
    message_key: str
    max_sessions = 256
    max_marks = 8
    max_records = 1024
    max_bytes = 32 << 20

    def session_id(self, path, native_id):
        return native_id

    @abstractmethod
    def decode(self, row):
        """Return the record and its decoded byte cost."""

    def _decode(self, row):
        for value in row:
            if isinstance(value, InvalidRecord):
                return value, 0
            if isinstance(value, float) and not isfinite(value):
                return InvalidRecord("invalid SQLite number"), 0
        return self.decode(row)

    def message_fields(self, record):
        """Return the message's own fields, or None for a withdrawn row."""
        return record

    def _mark(self, db, native_id, pos):
        row = db.execute(self.records_sql, (native_id, pos, 1)).fetchone()
        if row is None or row["position"] != pos:
            return None
        record, _ = self._decode(row)
        if record is None or isinstance(record, InvalidRecord):
            return [pos, None, None]
        value = self.message_fields(record)
        if value is None:
            return [pos, record[self.message_key], None]
        return [pos, value.get(self.message_key), sha256(encode(value)).hexdigest()]

    def _marks(self, db, native_id, end):
        # Keep a small ordered tail. Multiple turns can be replaced between
        # polls, and a tool event may outlive the most recent answer.
        positions = db.execute(self.positions_sql, (native_id, end, self.max_marks)).fetchall()
        return [[role, self._mark(db, native_id, pos)] for pos, role in reversed(positions)]

    def _verify_rewrite(self, db, native_id, marks, index, current, replaced):
        """A replacement must start a new turn and replace a contiguous suffix."""
        role, (pos, uid, digest) = marks[index]
        if not digest or not current[2]:
            raise ValueError("Cannot verify archived SQLite history")
        if role != "user" or (current[1] == uid and (uid or not replaced)):
            raise ValueError("Conflicting message identity")
        if not index and len(marks) == self.max_marks:
            if db.execute(self.positions_sql, (native_id, pos - 1, 1)).fetchone():
                raise ValueError("Cannot verify earlier SQLite history")
        identities = {uid for _, (_, uid, _) in marks if uid}
        for _, mark in marks[index:]:
            row = current if mark[0] == pos else self._mark(db, native_id, mark[0])
            if row == mark or (row and row[1] in identities):
                raise ValueError("Cannot verify mixed SQLite history")

    def _boundary(self, db, native_id, anchor, tail):
        boundary = -1
        replaced = anchor["file"] != tail["file"]
        intact = True
        pruned_user = False
        marks = anchor["marks"]
        for index, (role, mark) in enumerate(marks):
            pos, uid, _ = mark
            current = self._mark(db, native_id, pos)
            if role == "user":
                pruned_user = current is None
            if current is None:
                if pos > tail["position"]:
                    # A shorter copy may be temporary. Keep the original cutoff.
                    return None
                if role == "assistant" and not pruned_user:
                    # A surviving question could inherit the next live answer.
                    raise ValueError("Cannot verify a partially removed SQLite turn")
                # A gap between turns does not make the following history new.
                intact = False
            elif current != mark:
                if replaced or current[2] is not None or current[1] not in (uid, None):
                    self._verify_rewrite(db, native_id, marks, index, current, replaced)
                    return boundary, False
                # Withdrawn and archived messages keep their positions.
                intact = False
            boundary = pos
        return boundary, intact

    def _unchanged(self, db, sid, tail, known):
        # Check all required fields inside the per-session error boundary.
        marks = known["marks"]
        saved = known["file"], known["position"], known["stamp"]
        pos = tail["position"]
        if saved != (tail["file"], pos, tail["stamp"]):
            return False
        # A reused position and timestamp alone cannot identify the tail.
        if marks:
            _, last = marks[-1]
            if last[0] == pos:
                return self._mark(db, sid, pos) == last
        return marks == self._marks(db, sid, pos)

    def _scan(self):
        sources, errors = {}, {}
        for path in sorted(self._root.glob(self.pattern)):
            relative = path.relative_to(self._root).as_posix()
            try:
                with snapshot(self._root, relative) as (db, identity):
                    initial = self.journal.needs_baseline or self.journal.baseline.get(relative, {}) is None
                    sessions = {}
                    # Only bounded numeric tail fields belong in the shared scan. A malformed
                    # message ID or payload must fail inside its own session's read.
                    for sid, pos, stamp in db.execute(self.sessions_sql):
                        if not isinstance(sid, str) or not isinstance(pos, int):
                            errors[relative] = ValueError("Invalid SQLite session or position")
                            continue
                        tail = {"file": identity, "position": pos, "stamp": _stamp(stamp)}
                        key = self.session_id(relative, sid)
                        known = self.journal.cursors.get(key) or (self.journal.baseline.get(relative) or {}).get(key)
                        try:
                            if initial:
                                tail["marks"] = self._marks(db, sid, pos)
                            elif known and self._unchanged(db, sid, tail, known):
                                continue
                        except Exception as exc:
                            errors[relative] = exc
                            if not initial:
                                continue
                            tail["marks"] = None
                        sessions[key] = sid, tail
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
                valid = row is not None and (row["position"], _stamp(row["stamp"])) == (
                    anchor["position"],
                    anchor["stamp"],
                )
            boundary = baseline["position"] if baseline else -1
            verified = -1
            if anchor and anchor["marks"] is not None:
                check = self._boundary(db, native_id, anchor, tail)
                if check is None:
                    return None
                verified, matches = check
                valid = valid and matches
                if not valid:
                    boundary = verified
            elif anchor and not valid:
                raise ValueError("Cannot verify SQLite history")
            start = previous["position"] + 1 if previous and valid else 0
            for row in db.execute(self.records_sql, (native_id, start, remaining)):
                record, cost = self._decode(row)
                if size + cost > budget:
                    if not records and budget == self.max_bytes:
                        raise ValueError("Oversized session record")
                    break
                records.append((row["position"], record))
                size += cost
                cursor = {"file": identity, "position": row["position"], "stamp": _stamp(row["stamp"])}
            if records:
                # A restart during a paged replay must still exclude the rest of the verified turn.
                if valid and cursor["position"] < verified:
                    cursor["marks"] = anchor["marks"]
                else:
                    cursor["marks"] = self._marks(db, native_id, max(cursor["position"], verified))
        if not records:
            return None, 0
        if baseline and baseline["marks"]:
            cursor["excluded_ids"] = [uid for _, (_, uid, _) in baseline["marks"] if uid]
        elif previous and "excluded_ids" in previous:
            cursor["excluded_ids"] = previous["excluded_ids"]
        # A writer may have committed more rows between discovery and this snapshot.
        page = SQLiteBatch(
            key,
            path,
            previous,
            cursor,
            records,
            max(cursor["position"], tail["position"]),
            boundary,
            reset=bool(previous and not valid),
        )
        return page, size

    async def _poll(self, scope):
        sources, errors = await complete_in_thread(self._scan)
        await self._baseline(scope, sources, errors)
        journal = self.journal
        pending = {
            key: (path, native_id, tail)
            for path, sessions in sources.items()
            for key, (native_id, tail) in sessions.items()
            if not (known := journal.cursors.get(key) or journal.baseline.get(path, {}).get(key))
            or known.get("marks") is None
            or known != tail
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
                result = await complete_in_thread(self._read, key, path, native_id, tail, remaining, budget)
                if result is None:
                    self._after = key
                    continue
                page, size = result
                if page is None:
                    more = True
                    break
                remaining -= len(page.records)
                budget -= size
                more |= page.cursor["position"] < tail["position"]
                try:
                    await journal.commit(scope, page)
                except InvalidTail:
                    # Rebuild the marks from a fresh snapshot, excluding the bad tail.
                    if len(page.records) > 1:
                        prefix = await complete_in_thread(
                            self._read, key, path, native_id, tail, len(page.records) - 1, size
                        )
                        if prefix and prefix[0] and prefix[0].cursor["position"] < page.tail:
                            await journal.commit(scope, prefix[0])
                            self._discard_boundary(path, key)
                    raise
                self._discard_boundary(path, key)
                files.add(path)
            except Exception as exc:
                errors[path] = exc
            self._after = key
        for path, exc in errors.items():
            self.logger.warning(f"Paused {path}: {type(exc).__name__}: {exc}")
        return {"files": len(files), "failed_files": len(errors), "has_more": more}
