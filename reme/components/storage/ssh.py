"""SSH exec backend for POSIX hosts with a shell and GNU or BSD utilities."""

import asyncio
import shlex
import stat
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from ...core.registry import R
from ...schema.file_system_error import FileSystemError
from ...schema.storage import BackendFileInfo
from ._remote import RemoteStorage, chunks

_STATUS = {40: "invalid_path", 41: "not_found", 42: "already_exists", 43: "not_directory", 44: "permission_denied"}


@R.register("ssh")
class SSHStorage(RemoteStorage):
    def __init__(self, *, backend="ssh", **kwargs):
        super().__init__(backend=backend, **kwargs)

    async def _prepare(self):
        system = await self._run("uname -s")
        self._gnu = system.strip() == b"Linux"
        self._format = "stat -c '%f %s %Y %X %d %i %y %z'" if self._gnu else "stat -f '%p %z %m %a %d %i %Fm %Fc'"

    def _guard(self, path, *, directory=False):
        # Check each component before using it. Always quote the complete absolute name.
        parts = self._path(path).split("/")[1:]
        checks = []
        for i in range(1, len(parts) + 1):
            name = shlex.quote("/" + "/".join(parts[:i]))
            checks.append(f"test ! -L {name} || exit 40")
            if directory or i < len(parts):
                checks.append(f"test -e {name} || exit 41")
                checks.append(f"test -d {name} || exit 43")
        return "; ".join(checks) + "; "

    @staticmethod
    def _status(code):
        if code != 0:
            raise FileSystemError(_STATUS.get(code, "io_error"), f"SSH file operation failed (exit {code})")

    async def _run(self, command):
        result = await self._connection.run("sh -c " + shlex.quote(command), encoding=None)
        self._status(result.exit_status)
        return result.stdout

    def _info(self, path, raw):
        mode, size, mtime, atime, device, inode, stamp = raw.strip().split(maxsplit=6)
        bits = int(mode, 16 if self._gnu else 8)
        kind = "directory" if stat.S_ISDIR(bits) else "file" if stat.S_ISREG(bits) else "special"
        if stat.S_ISLNK(bits):
            kind = "symlink"
        return BackendFileInfo(
            path,
            kind,
            int(size),
            datetime.fromtimestamp(int(mtime), timezone.utc),
            f"{inode.decode()}:{int(size)}:{stamp.decode()}",
            datetime.fromtimestamp(int(atime), timezone.utc),
            file_id=f"{device.decode()}:{inode.decode()}",
        )

    async def _stat(self, path):
        name = shlex.quote(self._path(path))
        command = self._guard(path) + f"test -e {name} || exit 41; {self._format} {name}"
        return self._info(path, await self._run(command))

    async def iterdir(self, path):
        self._check_path(path)
        name = shlex.quote(self._path(path))
        command = (
            self._guard(path, directory=True)
            + f"cd {name} || exit 44; "
            + 'for f in ./* ./.[!.]* ./..?*; do test -e "$f" || test -L "$f" || continue; '
            + "info=$("
            + self._format
            + ' "$f") || { test ! -e "$f" && continue; exit 1; }; '
            + r"""printf '%s\0%s\n' "$f" "$info"; done"""
        )
        async with self._request():
            process = await self._connection.create_process("sh -c " + shlex.quote(command), encoding=None)
        async with process:
            while True:
                async with self._request():
                    try:
                        filename = await process.stdout.readuntil(b"\0")
                    except asyncio.IncompleteReadError as exc:
                        if exc.partial:
                            raise FileSystemError("io_error", "truncated SSH directory listing") from exc
                        self._status((await process.wait()).exit_status)
                        return
                    raw = await process.stdout.readline()
                if not raw.endswith(b"\n"):
                    raise FileSystemError("io_error", "truncated SSH file metadata")
                child = path.child(filename[2:-1].decode())
                if not self._private(child):
                    yield self._info(child, raw)

    @asynccontextmanager
    async def _reader(self, path):
        name = shlex.quote(self._path(path))
        command = self._guard(path) + f"test -f {name} || exit 40; cat {name}"
        async with self._request():
            process = await self._connection.create_process("sh -c " + shlex.quote(command), encoding=None)
        async with process:

            async def read(size):
                try:
                    return await process.stdout.readexactly(size)
                except asyncio.IncompleteReadError as exc:
                    self._status((await process.wait()).exit_status)
                    return exc.partial

            yield read

    async def _check_writable(self, path):
        name = shlex.quote(self._path(path))
        await self._run(self._guard(path) + f"test -w {name} || exit 44")

    @asynccontextmanager
    async def _upload(self, path, data):
        name = shlex.quote(self._path(path))
        command = self._guard(path) + f"umask 077; set -C; exec 3>{name}; echo ready; cat >&3"
        async with self._request():
            process = await self._connection.create_process("sh -c " + shlex.quote(command), encoding=None)
        async with process:
            async with self._request():
                if await process.stdout.readline() != b"ready\n":
                    raise FileSystemError("io_error", "cannot create SSH temporary file")
            async with self._temporary(path):
                async for chunk in chunks(data):
                    async with self._request():
                        process.stdin.write(chunk)
                        await process.stdin.drain()
                async with self._request():
                    process.stdin.write_eof()
                    self._status((await process.wait()).exit_status)
                yield

    async def _change(self, method, path, target=None, *, overwrite=False, times=None):
        name = shlex.quote(self._path(path))
        command = self._guard(path)
        if method == "rename":
            dst = shlex.quote(self._path(target))
            command += self._guard(target) + f"test ! -d {dst} || exit 42; "
            flags = "-f" if overwrite else "-n"
            if self._gnu:
                flags += " -T"
            command += f"mv {flags} {name} {dst} || exit 1; test ! -e {name} || exit 42"
        elif method == "set_times":
            for flag, value in zip(("-a", "-m"), times):
                if value is not None:
                    stamp = datetime.fromtimestamp(value // 10**9, timezone.utc).strftime("%Y%m%d%H%M.%S")
                    command += f"TZ=UTC touch -c {flag} -t {stamp} {name} || exit 1; "
        else:
            command += {"unlink": "unlink", "mkdir": "mkdir", "rmdir": "rmdir"}[method] + " " + name
        await self._run(command)
