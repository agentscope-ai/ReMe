"""SSH exec backend for POSIX hosts with a shell and GNU or BSD utilities."""

import asyncio
import re
import shlex
import stat
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from reme.app import register
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.schema.storage import (
    FileStat,
    UnsupportedEntry,
    listed_child,
)

from ._remote import RemoteStorage

_STATUS = {40: "invalid_path", 41: "not_found", 42: "already_exists", 43: "not_directory", 44: "permission_denied"}


@register("ssh")
class SSHStorage(RemoteStorage):
    def __init__(self, *, backend="ssh", **kwargs):
        super().__init__(backend=backend, **kwargs)

    async def _prepare(self):
        system = await self._run("uname -s")
        self._gnu = system.strip() == b"Linux"
        self._format = (
            "stat -c '%f %s %Y %X %d %i %u %g %Z %h %b %y %x %z'"
            if self._gnu
            else "stat -f '%p %z %m %a %d %i %u %g %c %l %b %.9Fm %.9Fa %.9Fc'"
        )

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

    async def _run(self, command, *, published=None):
        result = await self._connection.run("sh -c " + shlex.quote(command), encoding=None)
        if published is not None and result.exit_status == 45:
            raise FileSystemError("io_error", "cannot restore file permissions", changed_paths=[published])
        self._status(result.exit_status)
        return result.stdout

    def _info(self, path, raw):
        mode, size, mtime, atime, device, inode, uid, gid, ctime, links, blocks, stamp = raw.strip().split(maxsplit=11)
        fractions = re.findall(rb"\.(\d+)", stamp)

        def nanos(seconds, index):
            fraction = fractions[index] if len(fractions) == 3 else b""
            return int(seconds) * 10**9 + int(fraction[:9].ljust(9, b"0"))

        modified = nanos(mtime, 0)
        changed = nanos(ctime, 2)
        bits = int(mode, 16 if self._gnu else 8)
        kind = "directory" if stat.S_ISDIR(bits) else "file" if stat.S_ISREG(bits) else "special"
        if stat.S_ISLNK(bits):
            kind = "symlink"
        return FileStat(
            path,
            kind,
            int(size),
            mtime_ns=modified,
            atime_ns=nanos(atime, 1),
            ctime_ns=changed,
            change_token=(
                f"{device.decode()}:{inode.decode()}:{int(size)}:{modified}:{changed}" if changed % 10**9 else None
            ),
            inode=int(inode),
            nlink=int(links),
            allocated_bytes=int(blocks) * 512,
            file_id=f"{device.decode()}:{inode.decode()}",
            mode=bits,
            uid=int(uid),
            gid=int(gid),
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
                child = listed_child(path, filename[2:-1])
                if isinstance(child, UnsupportedEntry):
                    yield child
                elif not self._private(child):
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
                async for chunk in data:
                    async with self._request():
                        process.stdin.write(chunk)
                        await process.stdin.drain()
                async with self._request():
                    process.stdin.write_eof()
                    self._status((await process.wait()).exit_status)
                yield

    async def _replace(self, path, target, previous):
        staged = await self._stat(path)
        mode = previous.replacement_mode(staged.uid, staged.gid)
        await self._change("rename", path, target, overwrite=True, mode=mode)

    async def _change(self, method, path, target=None, *, overwrite=False, times=None, mode=None):
        name = shlex.quote(self._path(path))
        command = self._guard(path)
        if method in ("rename", "rename_directory"):
            dst = shlex.quote(self._path(target))
            command += self._guard(target) + f"test ! -d {dst} || exit 42; "
            flags = "-f" if overwrite else "-n"
            if self._gnu:
                flags += " -T"
            if mode is not None:
                command += f"exec 3<{name} || exit 44; test -e /dev/fd/3 || exit 44; "
            command += f"mv {flags} {name} {dst} || exit 1; test ! -e {name} || exit 42"
            if mode is not None:
                command += f"; chmod {mode:03o} /dev/fd/3 || exit 45"
        elif method == "set_times":
            for flag, value in zip(("-a", "-m"), times):
                if value is not None:
                    stamp = datetime.fromtimestamp(value // 10**9, timezone.utc).strftime("%Y%m%d%H%M.%S")
                    command += f"TZ=UTC touch -c {flag} -t {stamp} {name} || exit 1; "
        else:
            command += {"unlink": "unlink", "mkdir": "mkdir", "rmdir": "rmdir"}[method] + " " + name
        await self._run(command, published=target)
