"""Conditionally updated workspace records shared by consumers of a scoped file view."""

import json

from reme.core.schema.file_path import PathGrant, RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.schema.storage import WriteCondition

from .context import CallScope


def writable(*paths):
    """Allow creating missing ancestors, without granting access to siblings."""
    ancestors = (RemePath(p.parts[:i]) for p in paths for i in range(1, len(p.parts)))
    grants = (*paths, *(PathGrant(p, recursive=False) for p in ancestors))
    return CallScope(grants, grants)


async def existing(files, path):
    try:
        return await files.read_blob(path)
    except FileSystemError as exc:
        if exc.code != "not_found":
            raise
    return None


def record_capacity(file_system, *, shared_budget):
    """A full record must still fit the next conditional update."""
    limits = file_system.limits
    reads = file_system.storage.record_read_passes
    passes = sum(reads) if shared_budget else max(reads)
    return min(limits.max_file_bytes, limits.max_total_write_bytes, limits.max_total_read_bytes // passes)


def encode_record(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


async def save(files, path, data, previous):
    condition = (
        WriteCondition.match(previous.change_token, require_writable=True) if previous else WriteCondition("missing")
    )
    if not isinstance(data, bytes):
        data = encode_record(data)
    if previous and previous.data == data:
        return previous.change_token
    return (await files.write_bytes(path, data, condition=condition)).change_token


async def update_json(files, path, change):
    """Retry a pure read-modify-write operation when a concurrent writer wins."""
    for attempt in range(3):
        try:
            previous = await existing(files, path)
            record = json.loads(previous.data) if previous else {}
            result = change(record)
            if record:
                await save(files, path, record, previous)
            return result
        except FileSystemError as exc:
            if attempt == 2 or exc.code not in {"already_exists", "file_conflict"}:
                raise
