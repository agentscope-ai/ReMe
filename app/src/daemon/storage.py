"""Single-writer store. All transactions run inside the daemon process."""

import json
import sqlite3
import time

from ..schema.common import FlowError, now

FINAL = {"succeeded", "cancelled", "failed", "lost"}


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version != 5 and (version or self.db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()):
            self.db.close()
            raise ValueError("unsupported state schema: select a new workspace.instance")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA auto_vacuum=INCREMENTAL;
        CREATE TABLE IF NOT EXISTS tasks(
            id TEXT PRIMARY KEY, owner TEXT, name TEXT, state TEXT, finished REAL,
            reconcile INTEGER, payload TEXT, params TEXT);
        CREATE TABLE IF NOT EXISTS task_order(seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE);
        PRAGMA user_version=5;
        CREATE TRIGGER IF NOT EXISTS tasks_order_insert AFTER INSERT ON tasks BEGIN
            INSERT INTO task_order(id) VALUES (NEW.id);
        END;
        CREATE TRIGGER IF NOT EXISTS tasks_order_delete AFTER DELETE ON tasks BEGIN
            DELETE FROM task_order WHERE id=OLD.id;
        END;
        CREATE INDEX IF NOT EXISTS active ON tasks(state);
        CREATE INDEX IF NOT EXISTS by_owner ON tasks(owner,name);
        CREATE INDEX IF NOT EXISTS pending_by_owner ON tasks(owner,name) WHERE finished IS NULL;
        CREATE TABLE IF NOT EXISTS schedules(name TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS service_state(name TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS service_history(id INTEGER PRIMARY KEY, payload TEXT);
        """)
        self.tasks = TaskStore(self.db)

    def get(self, name, default=None):
        row = self.db.execute("SELECT value FROM service_state WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else default

    def save(self, name, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO service_state VALUES (?,?)", (name, json.dumps(value)))

    def event(self, kind, worker_id, **fields):
        with self.db:
            self.db.execute(
                "INSERT INTO service_history(payload) VALUES (?)",
                (json.dumps(dict(time=now(), kind=kind, worker_id=worker_id, **fields)),),
            )
            self.db.execute(
                "DELETE FROM service_history WHERE id NOT IN "
                "(SELECT id FROM service_history ORDER BY id DESC LIMIT 100)"
            )

    def history(self):
        return [json.loads(row[0]) for row in self.db.execute("SELECT payload FROM service_history ORDER BY id DESC")]

    def paused(self):
        return [r[0] for r in self.db.execute("SELECT name FROM schedules")]

    def pause(self, name, paused):
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO schedules VALUES (?)" if paused else "DELETE FROM schedules WHERE name=?",
                (name,),
            )

    def close(self):
        self.db.close()


class TaskStore:
    def __init__(self, db):
        self.db = db

    def active(self):
        """Return deduplication inputs to the worker without publishing them in task history."""
        rows = self.db.execute("SELECT id,name,state,owner,params FROM tasks WHERE finished IS NULL ORDER BY rowid")
        return [
            dict(task_id=tid, name=name, status=state, owner=owner, args=json.loads(params))
            for tid, name, state, owner, params in rows
        ]

    def pending(self, owner, name, params):
        # The daemon is the sole writer. Submission never yields between this check and insert.
        return self.db.execute(
            "SELECT id AS task_id,state FROM tasks "
            "WHERE finished IS NULL AND owner=? AND name=? AND params=? LIMIT 1",
            (owner, name, json.dumps(params, sort_keys=True)),
        ).fetchone()

    def insert(self, record, params, reconcile):
        with self.db:
            self.db.execute(
                "INSERT INTO tasks VALUES (?,?,?,?,NULL,?,?,?)",
                (
                    record["task_id"],
                    record["owner"],
                    record["name"],
                    record["state"],
                    int(reconcile),
                    json.dumps(record),
                    json.dumps(params, sort_keys=True),
                ),
            )

    def save(self, record, **changes):
        record.update(changes)
        ended = record["state"] in FINAL
        if ended:
            record.setdefault("finished_at", now())
        with self.db:
            self.db.execute(
                "UPDATE tasks SET state=?,payload=?,finished=coalesce(finished,?) WHERE id=?",
                (record["state"], json.dumps(record), time.time() if ended else None, record["task_id"]),
            )
        return record

    def get(self, tid):
        row = self.db.execute("SELECT payload FROM tasks WHERE id=?", (tid,)).fetchone()
        if not row:
            raise FlowError("not_found")
        return json.loads(row[0])

    def params(self, tid):
        return json.loads(self.db.execute("SELECT params FROM tasks WHERE id=?", (tid,)).fetchone()[0])

    @staticmethod
    def _filters(owner=None, name=None, state=None, *, pending=False, targets=None):
        args = []
        filters = ["finished IS NULL" if pending else "1"]
        for col, v in (("owner", owner), ("name", name), ("state", state)):
            if v is not None:
                filters.append(col + "=?")
                args.append(v)
        if targets is not None:
            filters.append("name IN (" + ",".join("?" for _ in targets) + ")" if targets else "0")
            args.extend(targets)
        return " AND ".join(filters), args

    def rows(self, owner=None, name=None, state=None, *, pending=False, limit=None):
        where, args = self._filters(owner, name, state, pending=pending)
        sql = "SELECT payload FROM tasks WHERE " + where + " ORDER BY rowid LIMIT ?"
        return [json.loads(row[0]) for row in self.db.execute(sql, (*args, -1 if limit is None else limit))]

    def counts(self, owner=None, name=None, *, targets=None, pending=False):
        where, args = self._filters(owner, name, pending=pending, targets=targets)
        sql = "SELECT state, count(*) FROM tasks WHERE " + where + " GROUP BY state"
        return dict(self.db.execute(sql, args))

    def page(self, req, owner, targets):
        where, args = self._filters(owner, req.name, req.state, targets=targets)
        offset = 0
        if req.cursor:
            prefix, _, number = req.cursor.rpartition("-")
            if not number.isdecimal() or len(number) > 19 or int(number) >= 2**63:
                raise FlowError("invalid_request", "cursor")
            if prefix == "task":
                where += " AND seq < ?"
                args.append(int(number))
            elif req.cursor.isdecimal():
                offset = int(number)
            else:
                raise FlowError("invalid_request", "cursor")
        sql = (
            "SELECT seq, payload FROM task_order JOIN tasks USING(id) WHERE "
            + where
            + " ORDER BY seq DESC LIMIT ? OFFSET ?"
        )
        for seq, payload in self.db.execute(sql, (*args, req.limit + 1, offset)):
            yield seq, json.loads(payload)

    def acknowledge(self, tid, owner=None):
        with self.db:
            changed = self.db.execute(
                "UPDATE tasks SET reconcile=0 WHERE id=? AND finished IS NOT NULL AND (? IS NULL OR owner=?)",
                (tid, owner, owner),
            )
            if not changed.rowcount:
                raise FlowError("not_found")

    def candidates(self, days, limit, owner=None, name=None, policy=None, *, allowed=None):
        rows = self.db.execute(
            """SELECT id,state,finished,name FROM tasks WHERE finished IS NOT NULL AND reconcile=0
            AND (? IS NULL OR owner=?) AND (? IS NULL OR name=?) ORDER BY finished DESC""",
            (owner, owner, name, name),
        )
        ids = []
        for i, row in enumerate(rows):
            if allowed and not allowed(row["name"]):
                continue
            keep = policy.failure_days if policy and row["state"] == "failed" else days
            if row["finished"] < time.time() - keep * 86400 or (policy and i >= policy.history_limit):
                ids.append(row["id"])
        return ids[-limit:]

    def delete(self, tid):
        with self.db:
            changed = self.db.execute("DELETE FROM tasks WHERE id=? AND reconcile=0 AND finished IS NOT NULL", (tid,))
            if not changed.rowcount:
                raise FlowError("protected_task")

    def compact(self):
        self.db.execute("PRAGMA incremental_vacuum(128)")
