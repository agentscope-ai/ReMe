"""Read committed SQLite rows from configured Harness directories, including live WAL data."""

from abc import abstractmethod
from bisect import bisect_left
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path

from reme_app.utils import complete_in_thread
from reme.plugins.context.components.resource_store.harness.transcript import encode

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


def _fingerprint(uid):
    return sha256(uid.encode()).hexdigest()


@dataclass(frozen=True, kw_only=True)
class SQLiteBatch(SessionBatch):
    excluded: list[str]

    def accept(self, progress, row, historical):
        if not historical and self.excluded:
            # A producer can append an old message under a new sequence number.
            digest = _fingerprint(row["message_id"])
            index = bisect_left(self.excluded, digest)
            if index < len(self.excluded) and self.excluded[index] == digest:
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
    def historical_ids(self, db, native_id, end):
        """Stream stable message IDs from the initial read transaction."""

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

    def _index_history(self, db, sid, cutoff):
        # A short tail detects rewrites, but even the oldest message may be appended again.
        # Keep the full lookup in the paged baseline, not in each cursor and ownership record.
        end = cutoff["position"]
        marks = cutoff["marks"] if cutoff["marks"] is not None else self._marks(db, sid, end)
        excluded = {_fingerprint(uid) for uid in self.historical_ids(db, sid, end)}
        excluded.update(_fingerprint(uid) for _, (_, uid, _) in marks if uid)
        return {**cutoff, "marks": marks, "excluded": sorted(excluded)}

    def _scan(self):
        journal = self.journal
        baseline = journal.baseline.copy()
        pending, errors = {}, {}
        for path in sorted(self._root.glob(self.pattern)):
            relative = path.relative_to(self._root).as_posix()
            saved = baseline.get(relative, {})
            initial = journal.needs_baseline or saved is None
            boundaries = {} if initial else saved.copy()
            try:
                with snapshot(self._root, relative) as (db, identity):
                    sessions = {}
                    for sid, pos, stamp in db.execute(self.sessions_sql):
                        if not isinstance(sid, str) or not isinstance(pos, int):
                            errors[relative] = ValueError("Invalid SQLite session or position")
                            continue
                        key = self.session_id(relative, sid)
                        tail = {"file": identity, "position": pos, "stamp": _stamp(stamp)}
                        if initial:
                            # Save the original position even if a payload needs repair.
                            boundaries[key] = {**tail, "marks": None}
                        try:
                            cutoff = boundaries.get(key)
                            if cutoff and "excluded" not in cutoff:
                                if cutoff["file"] != identity or pos < cutoff["position"]:
                                    raise ValueError("Cannot verify the initial SQLite snapshot")
                                boundaries[key] = cutoff = self._index_history(db, sid, cutoff)
                                if initial:
                                    continue
                            known = journal.cursors.get(key) or cutoff
                            if not known or not self._unchanged(db, sid, tail, known):
                                sessions[key] = relative, sid, tail
                        except Exception as exc:
                            errors[relative] = exc
                    pending.update(sessions)
                    if boundaries or initial:
                        baseline[relative] = boundaries
            except Exception as exc:
                errors[relative] = exc
                if initial:
                    baseline[relative] = None
        return pending, errors, baseline

    async def _restore(self, scope):
        self._root = Path(self.journal.root)
        self._after = ""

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
            boundary = baseline["position"] if baseline and not previous else -1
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
        excluded = baseline["excluded"] if baseline else []
        if previous and previous.get("excluded_ids"):
            # Earlier cursors may be the only remaining evidence of an already removed history.
            cursor["excluded_ids"] = previous["excluded_ids"]
            excluded = sorted([*excluded, *map(_fingerprint, previous["excluded_ids"])])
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
            excluded=excluded,
        )
        return page, size

    async def _poll(self, scope):
        journal = self.journal
        pending, errors, baseline = await complete_in_thread(self._scan)
        if journal.needs_baseline or baseline != journal.baseline:
            await journal.save_baseline(scope, baseline)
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
                    raise
                files.add(path)
            except Exception as exc:
                errors[path] = exc
            self._after = key
        for path, exc in errors.items():
            self.logger.warning(f"Paused {path}: {type(exc).__name__}: {exc}")
        return {"files": len(files), "failed_files": len(errors), "has_more": more}
