"""Transactional filesystem with a connection owned by one worker."""

import asyncio
import importlib
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from reme.app import register
from reme.app.utils.concurrency import finish_cleanup
from reme.core.schema.file_path import BackendPath, validate_portable_filename
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.schema.storage import (
    BackendMutationReceipt,
    FileStat,
    StorageOperations,
    UnsupportedEntry,
    listed_child,
)

from .base import BaseStorage

APPLICATION_ID = 0x524D4653
COLUMNS = "id, parent, name, kind, size, mtime, atime, btime, ctime, revision"


@register("sqlite")
class SQLiteStorage(BaseStorage):
    guarantees = StorageOperations(
        exclusive_create=True,
        atomic_replace=True,
        atomic_rename=True,
        condition_check="atomic",
    )

    def __init__(self, *, name="sqlite_default", backend="sqlite", **kwargs):
        super().__init__(name=name, backend=backend, **kwargs)
        validate_portable_filename(self.name, suffix=".db-journal")
        self._connection = None
        self._sqlite = None
        self._database_id = None

    @property
    def database(self):
        return BackendPath((*self.workspace_dirs.storage_dir.split("/"), "sqlite", f"{self.name}.db"))

    async def _start(self):
        try:
            self._sqlite = importlib.import_module("sqlite3")
        except ImportError as exc:
            raise FileSystemError("missing_dependency", "SQLite backend requires Python sqlite3") from exc
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reme-sqlite")
        await self._io(self._open)

    async def _close(self):
        if self._executor is None:
            return
        try:
            if self._connection is not None:
                await self._io(self._connection.close)
        finally:
            self._connection = None
            executor, self._executor = self._executor, None
            await finish_cleanup(asyncio.to_thread(executor.shutdown, wait=True))

    async def _io(self, function, *args):
        try:
            return await super()._io(function, *args)
        except self._sqlite.Error as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
            category = "busy" if code in (self._sqlite.SQLITE_BUSY, self._sqlite.SQLITE_LOCKED) else "io_error"
            raise FileSystemError(category, "SQLite storage operation failed") from exc

    def _open(self):
        sqlite3 = self._sqlite
        workspace = self.paths.workspace.resolve()
        path = workspace.joinpath(*self.database.parts)
        if path.resolve() != path:
            raise FileSystemError("invalid_path", "database path cannot contain symlinks")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.resolve() != path:
            raise FileSystemError("invalid_path", "database path cannot contain symlinks")
        self._connection = sqlite3.connect(path, isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        db = self._connection
        application = db.execute("PRAGMA application_id").fetchone()[0]
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        }
        if application == APPLICATION_ID:
            if db.execute("PRAGMA user_version").fetchone()[0] != 2 or tables != {"entries", "metadata"}:
                raise FileSystemError("invalid_storage", "unsupported or damaged SQLite filesystem")
        elif application != 0 or tables:
            raise FileSystemError("invalid_storage", "database is not a ReMe filesystem")
        if application == APPLICATION_ID:
            identity = db.execute("SELECT value FROM metadata WHERE key='id'").fetchone()
            root = db.execute("SELECT kind FROM entries WHERE id=1 AND parent IS NULL AND name=''").fetchone()
            if identity is None or not identity[0] or root is None or root[0] != "directory":
                raise FileSystemError("invalid_storage", "damaged SQLite filesystem")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        if application != APPLICATION_ID:
            with self._transaction():
                db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                db.execute("INSERT OR IGNORE INTO metadata VALUES ('id', ?)", (uuid.uuid4().hex,))
                db.execute(
                    "CREATE TABLE IF NOT EXISTS entries ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, parent INTEGER REFERENCES entries(id), "
                    "name TEXT NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('file','directory')), "
                    "content BLOB, size INTEGER NOT NULL DEFAULT 0, mtime INTEGER NOT NULL, atime INTEGER NOT NULL, "
                    "btime INTEGER NOT NULL, ctime INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 1, "
                    "UNIQUE(parent, name))"
                )
                now = time.time_ns()
                db.execute(
                    "INSERT OR IGNORE INTO entries(id,parent,name,kind,mtime,atime,btime,ctime) "
                    "VALUES (1,NULL,'','directory',?,?,?,?)",
                    (now, now, now, now),
                )
                db.execute(f"PRAGMA application_id={APPLICATION_ID}")
                db.execute("PRAGMA user_version=2")
        self._database_id = db.execute("SELECT value FROM metadata WHERE key='id'").fetchone()[0]

    @contextmanager
    def _transaction(self, *, read_only=False):
        self._connection.execute("BEGIN" if read_only else "BEGIN IMMEDIATE")
        try:
            yield
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise

    def _entry(self, path):
        if not isinstance(path, BackendPath):
            raise TypeError("backend operations require BackendPath")
        entry = self._connection.execute(f"SELECT {COLUMNS} FROM entries WHERE id=1").fetchone()
        for name in path.parts:
            if entry["kind"] != "directory":
                raise FileSystemError("not_directory", "ancestor is not a directory")
            entry = self._child(entry["id"], name)
            if entry is None:
                raise FileSystemError("not_found", "file does not exist")
        return entry

    def _child(self, parent, name):
        return self._connection.execute(
            f"SELECT {COLUMNS} FROM entries WHERE parent=? AND name=?", (parent, name)
        ).fetchone()

    def _parent(self, path):
        if path.is_root:
            raise FileSystemError("permission_denied", "cannot mutate a storage root")
        parent = self._entry(BackendPath(path.parts[:-1]))
        if parent["kind"] != "directory":
            raise FileSystemError("not_directory", "parent is not a directory")
        return parent

    def _token(self, entry):
        return f"{self._database_id}:{entry['id']}:{entry['revision']}"

    def _info(self, path, entry):
        return FileStat(
            path,
            entry["kind"],
            entry["size"],
            entry["mtime"],
            self._token(entry),
            entry["atime"],
            file_id=str(entry["id"]),
            btime_ns=entry["btime"],
            ctime_ns=entry["ctime"],
            nlink=1,
        )

    def _touch(self, parent):
        self._connection.execute(
            "UPDATE entries SET mtime=?,ctime=?,revision=revision+1 WHERE id=?",
            (time.time_ns(), time.time_ns(), parent),
        )

    async def stat(self, path):
        return self._info(path, await self._io(self._entry, path))

    async def iterdir(self, path):
        entry = await self._io(self._entry, path)
        if entry["kind"] != "directory":
            raise FileSystemError("not_directory", "not a directory")
        last = ""
        while True:

            def page():
                return self._connection.execute(
                    f"SELECT {COLUMNS} FROM entries WHERE parent=? AND name>? ORDER BY name LIMIT 128",
                    (entry["id"], last),
                ).fetchall()

            rows = await self._io(page)
            if not rows:
                return
            for row in rows:
                child = listed_child(path, row["name"])
                yield child if isinstance(child, UnsupportedEntry) else self._info(child, row)
            last = rows[-1]["name"]

    def _read_group(self, paths, file_limit, remaining):
        with self._transaction(read_only=True):
            return super()._read_group(paths, file_limit, remaining)

    def _read_small(self, path, limit):
        entry = self._entry(path)
        if entry["kind"] != "file":
            raise FileSystemError("is_directory", "not a regular file")
        if entry["size"] > limit:
            return None
        row = self._connection.execute(
            "SELECT content FROM entries WHERE id=? AND length(content)=?", (entry["id"], entry["size"])
        ).fetchone()
        if row is None:
            raise FileSystemError("file_conflict", "file size mismatch")
        return row[0]

    async def read_bytes(self, path):
        before = await self._io(self._entry, path)
        if before["kind"] != "file":
            raise FileSystemError("is_directory", "not a regular file")
        offset = 0
        while offset < before["size"]:

            def chunk():
                # Pin the revision and blob to one snapshot. Release both before yielding
                # so a paused reader never holds a transaction on the shared connection.
                with self._transaction(read_only=True):
                    row = self._connection.execute(
                        "SELECT revision FROM entries WHERE id=?", (before["id"],)
                    ).fetchone()
                    if row is None or row[0] != before["revision"]:
                        raise FileSystemError("file_conflict", "file changed while reading")
                    with self._connection.blobopen("entries", "content", before["id"], readonly=True) as blob:
                        if len(blob) != before["size"]:
                            raise FileSystemError("file_conflict", "file changed while reading")
                        blob.seek(offset)
                        return blob.read(65536 if offset == 0 else 262144)

            data = await self._io(chunk)
            yield data
            offset += len(data)
        if (await self.stat(path)).change_token != self._token(before):
            raise FileSystemError("file_conflict", "file changed while reading")

    async def write_bytes(self, path, data, *, condition):
        if not isinstance(data, bytes):
            data = b"".join([chunk async for chunk in data])

        def write():
            with self._transaction():
                parent = self._parent(path)
                previous = self._child(parent["id"], path.parts[-1])
                if previous is not None and previous["kind"] != "file":
                    raise FileSystemError("is_directory", "not a regular file")
                if previous is not None and condition.source_file_id is not None:
                    self._check_distinct_files(condition.source_file_id, str(previous["id"]))
                if condition.kind == "missing" and previous is not None:
                    raise FileSystemError("already_exists", "file already exists")
                if condition.kind == "match" and (previous is None or self._token(previous) != condition.change_token):
                    raise FileSystemError("file_conflict", "file changed")
                now = time.time_ns()
                if previous is None:
                    self._connection.execute(
                        "INSERT INTO entries(parent,name,kind,content,size,mtime,atime,btime,ctime) "
                        "VALUES (?,?,'file',?,?,?,?,?,?)",
                        (parent["id"], path.parts[-1], data, len(data), now, now, now, now),
                    )
                else:
                    self._connection.execute(
                        "UPDATE entries SET content=?,size=?,mtime=?,ctime=?,revision=revision+1 WHERE id=?",
                        (data, len(data), now, now, previous["id"]),
                    )
                self._touch(parent["id"])
                change_token = self._token(self._entry(path))
            return BackendMutationReceipt((path,), change_token, True)

        return await self._io(write)

    async def append_bytes(self, path, data, *, condition):
        def append():
            with self._transaction():
                entry = self._entry(path)
                if entry["kind"] != "file":
                    raise FileSystemError("is_directory", "not a regular file")
                if condition.kind == "missing":
                    raise FileSystemError("already_exists", "file already exists")
                if condition.kind == "match" and self._token(entry) != condition.change_token:
                    raise FileSystemError("file_conflict", "file changed")
                self._connection.execute(
                    "UPDATE entries SET content=CAST(content || ? AS BLOB), size=size+?, "
                    "mtime=?, ctime=?, revision=revision+1 WHERE id=?",
                    (data, len(data), time.time_ns(), time.time_ns(), entry["id"]),
                )
                self._touch(entry["parent"])
                return BackendMutationReceipt((path,), self._token(self._entry(path)), True)

        return await self._io(append)

    async def mkdir(self, path):
        def create():
            with self._transaction():
                parent = self._parent(path)
                if self._child(parent["id"], path.parts[-1]) is not None:
                    raise FileSystemError("already_exists", "path already exists")
                now = time.time_ns()
                self._connection.execute(
                    "INSERT INTO entries(parent,name,kind,mtime,atime,btime,ctime) " "VALUES (?,?,'directory',?,?,?,?)",
                    (parent["id"], path.parts[-1], now, now, now, now),
                )
                self._touch(parent["id"])
            return BackendMutationReceipt((path,), atomic=True)

        return await self._io(create)

    async def rename(self, src, dst, *, overwrite=False):
        def move():
            with self._transaction():
                self._parent(src)
                parent = self._parent(dst)
                entry = self._entry(src)
                if dst.parts[: len(src.parts)] == src.parts:
                    raise FileSystemError("invalid_path", "invalid move target")
                target = self._child(parent["id"], dst.parts[-1])
                if target is not None:
                    self._check_rename_target(self._info(src, entry), self._info(dst, target), overwrite=overwrite)
                    self._connection.execute("DELETE FROM entries WHERE id=?", (target["id"],))
                self._connection.execute(
                    "UPDATE entries SET parent=?,name=?,ctime=?,revision=revision+1 WHERE id=?",
                    (parent["id"], dst.parts[-1], time.time_ns(), entry["id"]),
                )
                for parent_id in {entry["parent"], parent["id"]}:
                    self._touch(parent_id)
                change_token = self._token(self._entry(dst))
            return BackendMutationReceipt((src, dst), change_token, True)

        return await self._io(move)

    async def unlink(self, path, *, expected_token=None):
        return await self._delete(path, directory=False, expected_token=expected_token)

    async def rmdir(self, path):
        return await self._delete(path, directory=True)

    async def _delete(self, path, *, directory, expected_token=None):
        def remove():
            with self._transaction():
                self._parent(path)
                entry = self._entry(path)
                if (entry["kind"] == "directory") != directory:
                    raise FileSystemError("not_directory" if directory else "is_directory", "unexpected file kind")
                if expected_token is not None and expected_token != self._token(entry):
                    raise FileSystemError("file_conflict", "file changed")
                if self._connection.execute("SELECT 1 FROM entries WHERE parent=? LIMIT 1", (entry["id"],)).fetchone():
                    raise FileSystemError("not_empty", "directory is not empty")
                self._connection.execute("DELETE FROM entries WHERE id=?", (entry["id"],))
                self._touch(entry["parent"])
            return BackendMutationReceipt((path,), atomic=True)

        return await self._io(remove)

    async def set_times(self, path, *, atime_ns=None, mtime_ns=None, expected_token=None):
        def update():
            with self._transaction():
                entry = self._entry(path)
                if expected_token is not None and expected_token != self._token(entry):
                    raise FileSystemError("file_conflict", "file changed")
                self._connection.execute(
                    "UPDATE entries SET atime=?,mtime=?,ctime=?,revision=revision+1 WHERE id=?",
                    (
                        entry["atime"] if atime_ns is None else atime_ns,
                        entry["mtime"] if mtime_ns is None else mtime_ns,
                        time.time_ns(),
                        entry["id"],
                    ),
                )
                change_token = self._token(self._entry(path))
            return BackendMutationReceipt((path,), change_token, True)

        return await self._io(update)
