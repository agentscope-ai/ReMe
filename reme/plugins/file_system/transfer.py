"""Bounded file and directory transfers through a scoped FileSystem view."""

import socket
import stat
import sys
import zipfile
from contextvars import ContextVar
from hashlib import blake2b
from os import urandom
from pathlib import Path
from tempfile import SpooledTemporaryFile

from reme.schema.file_path import (
    RemePath,
    portable_filename_key,
    validate_portable_filename,
)
from reme.schema.file_system_error import FileSystemError
from reme.schema.storage import WriteCondition
from reme.utils.concurrency import complete_in_thread

from .storage import LocalStorage

FILE = "application/octet-stream"
DIRECTORY = "application/zip"
transfer_input = ContextVar("reme_transfer_input", default=None)
_ORIGIN = b"ReMe-dir-origin-v1\0"


async def run_transfer(job, channel, **kwargs):
    token = transfer_input.set(channel)
    try:
        return await job(**kwargs)
    finally:
        transfer_input.reset(token)


def _directory_chain(storage, root, salt):
    """Identify existing disk ancestors root-first. A missing leaf never counts as an endpoint."""
    native = storage.paths.workspace.joinpath(*storage.root.parts, *root.parts)
    chain = []
    host = socket.gethostname()
    if sys.platform == "linux":
        try:
            host = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        except OSError:
            pass
    for path in (*reversed(native.parents), native):
        try:
            info = path.lstat()
        except (FileNotFoundError, PermissionError):
            return chain, None
        if not stat.S_ISDIR(info.st_mode):
            return chain, None
        if not info.st_ino:
            if path == native:
                return chain, None
            continue
        birth = getattr(info, "st_birthtime", info.st_ctime if sys.platform == "win32" else "")
        identity = f"{host}:{info.st_dev}:{info.st_ino}:{birth}".encode()
        chain.append(blake2b(identity, key=salt, digest_size=16).digest())
    return chain, chain[-1]


def _directory_origin(storage, root):
    salt = urandom(16)
    ancestors, leaf = _directory_chain(storage, root, salt)
    if leaf is None:
        return b""
    # ZIP comments survive both transports without sending the client's disk path.
    origin = _ORIGIN + salt + b"".join(ancestors)
    if len(origin) > zipfile.ZIP_MAX_COMMENT:
        raise ValueError("Directory path is too deep for a transfer origin")
    return origin


def _check_directory_origin(storage, root, comment):
    if not comment.startswith(_ORIGIN):
        return
    origin = comment[len(_ORIGIN) :]
    if len(origin) < 32 or len(origin) % 16:
        raise ValueError("Invalid directory transfer origin")
    ancestors, leaf = _directory_chain(storage, root, origin[:16])
    source = [origin[i : i + 16] for i in range(16, len(origin), 16)]
    if source[-1] in ancestors or leaf in source:
        raise ValueError("Source and destination directories overlap")


def spool():
    return SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b")


async def chunks(stream):
    stream.seek(0)
    while block := await complete_in_thread(stream.read, 65536):
        yield block


class TransferLengthError(ValueError):
    """The declared or received byte count violates the transfer limit."""


async def collect_stream(read, output, limit, expected):
    if expected is not None and (not expected.isascii() or not expected.isdecimal() or int(expected) > limit):
        raise TransferLengthError("Invalid or oversized transfer length")
    async for block in read:
        if output.tell() + len(block) > limit:
            raise TransferLengthError("Transfer limit exceeded")
        await complete_in_thread(output.write, block)
    if expected is not None and output.tell() != int(expected):
        raise TransferLengthError("Incomplete transfer")


def entries(archive, limits):
    result = {(): None}
    names, spelling = set(), {}
    total = 0
    members = archive.infolist()
    if len(members) > limits.max_entries:
        raise ValueError("Too many archive entries")
    for member in members:
        name = member.orig_filename
        directory = member.is_dir()
        parts = tuple(name.removesuffix("/").split("/"))
        RemePath(parts)
        kind = stat.S_IFMT(member.external_attr >> 16)
        if kind not in (0, stat.S_IFDIR if directory else stat.S_IFREG):
            raise ValueError("Special archive entries are unsupported")
        if member.flag_bits & 1 or member.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Expected unencrypted STORE entries")
        if len(parts) > limits.max_depth or parts in names or member.file_size > limits.max_file_bytes:
            raise ValueError("Duplicate or oversized archive entry")
        names.add(parts)
        total += member.file_size
        if total > limits.max_total_write_bytes or directory and member.file_size:
            raise ValueError("Invalid archive size")
        key = ()
        for depth, part in enumerate(parts, 1):
            validate_portable_filename(part)
            prefix = parts[:depth]
            key += (portable_filename_key(part),)
            if spelling.setdefault(key, prefix) != prefix:
                raise ValueError("Ambiguous archive filename")
            if depth < len(parts) and result.setdefault(prefix, None) is not None:
                raise ValueError("File used as a directory")
        if parts in result and not directory:
            raise ValueError("File conflicts with a directory")
        result[parts] = None if directory else member
    if len(result) > limits.max_entries + 1 or archive.testzip() is not None:
        raise ValueError("Invalid directory archive")
    return list(result.items())


async def export(files, root, limits, output):
    info = await files.stat(root)
    if info.kind == "file":
        data = (await files.read_blob(root)).data
        await complete_in_thread(output.write, data)
        return FILE
    if info.kind != "directory":
        raise ValueError("Expected a regular file or directory")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        if isinstance(files.fs.storage, LocalStorage):
            archive.comment = await complete_in_thread(_directory_origin, files.fs.storage, root)
        async for item in files.walk(root, hidden=True):
            if item.path == root:
                continue
            name = "/".join(item.path.relative_to(root))
            if item.kind == "directory":
                archive.mkdir(name + "/")
            elif item.kind == "file":
                blob = await files.read_blob(item.path)
                await complete_in_thread(archive.writestr, name, blob.data)
            else:
                raise ValueError("Special files cannot be transferred")
            if output.tell() > limits.max_total_read_bytes:
                raise ValueError("Directory exceeds transfer limit")
    if output.tell() > limits.max_total_read_bytes:
        raise ValueError("Archive exceeds transfer limit")
    return DIRECTORY


async def receive(files, root, media, data, overwrite, progress):
    limits = files.call.limits
    if media not in {FILE, DIRECTORY}:
        raise ValueError("Unsupported transfer media type")
    progress.update(
        kind="directory" if media == DIRECTORY else "file",
        path=str(root),
        files_copied=0,
        files_skipped=0,
        dirs_created=0,
        bytes_copied=0,
    )
    data.seek(0, 2)
    if data.tell() > (limits.max_file_bytes if media == FILE else limits.max_total_write_bytes):
        raise ValueError("Transfer exceeds size limit")
    data.seek(0)
    if media == DIRECTORY:
        with zipfile.ZipFile(data) as archive:
            files.resolve(root, write=True)
            if isinstance(files.fs.storage, LocalStorage):
                await complete_in_thread(_check_directory_origin, files.fs.storage, root, archive.comment)
            items = await complete_in_thread(entries, archive, limits)
            await _install(files, root, items, archive.read, overwrite, progress)
    else:
        await _install(files, root, [((), 0)], lambda _: _read_file(data), overwrite, progress)


def _read_file(stream):
    stream.seek(0)
    return stream.read()


async def _install(files, root, items, read, overwrite, progress):
    targets = []
    for parts, payload in items:
        target = root.join(parts)
        progress["path"] = str(target)
        files.resolve(target, write=True)
        try:
            info = await files.stat(target)
        except FileSystemError as exc:
            if exc.code != "not_found":
                raise
            condition = WriteCondition("missing")
        else:
            if (payload is None) != (info.kind == "directory"):
                raise ValueError(f"File/directory conflict at {target}")
            if payload is None:
                continue
            existing = await files.read_blob(target)
            if existing.data == await complete_in_thread(read, payload):
                progress["files_skipped"] += 1
                continue
            if not overwrite:
                raise ValueError(f"Destination already exists: {target}")
            condition = WriteCondition.match(existing.change_token, require_writable=True)
        targets.append((target, payload, condition))
    for target, payload, condition in targets:
        progress["path"] = str(target)
        if payload is not None and not target.parent.is_root:
            await files.mkdir(target.parent, parents=True)
        content = await complete_in_thread(read, payload) if payload is not None else None
        # A timeout can arrive after publication. Count only this entry's confirmed change.
        with files.call.invocation_scope(files.scope) as entry:
            try:
                if content is None:
                    await files.mkdir(target, parents=True)
                else:
                    await files.write_bytes(target, content, condition=condition)
            finally:
                if target in entry.changed_paths:
                    if content is None:
                        progress["dirs_created"] += 1
                    else:
                        progress["files_copied"] += 1
                        progress["bytes_copied"] += len(content)
    progress.pop("path", None)
