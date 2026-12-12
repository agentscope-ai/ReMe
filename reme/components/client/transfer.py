"""Client-owned disk selection for local and remote file transfers."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx

from ...schema.application_config import ApplicationConfig
from ...schema.file_path import RemePath
from ...schema.response import Response
from ..file_system import CallScope, FileSystem
from ..file_system.transfer import (
    FILE,
    chunks,
    collect_stream,
    export,
    receive,
    run_transfer,
    spool,
)
from ..storage import LocalStorage


class TransferError(ValueError):
    """Transfer failure with the progress known to the client at the time of failure."""

    def __init__(self, message, progress):
        self.progress = dict(progress)
        super().__init__(json.dumps({"error": message, "progress": self.progress}, ensure_ascii=False))


@asynccontextmanager
async def local_files(local_path):
    path = Path(local_path)
    if not path.is_absolute() or not path.name or ".." in path.parts:
        raise ValueError("local_path must name an absolute file or directory")
    # Pinned directory traversal rejects symlinks in every path component.
    root = RemePath(tuple(path.parts[1:]))
    context = SimpleNamespace(app_config=ApplicationConfig(workspace_dir=path.anchor))
    async with LocalStorage(app_context=context, _client_disk=True) as storage:
        async with FileSystem(storage=storage) as fs:
            # Parent creation may traverse missing ancestors; all targets are
            # constructed from the client's chosen path and validated members.
            scope = CallScope(read_paths=[RemePath()], write_paths=[RemePath()])
            async with fs.files(scope=scope) as files:
                yield files, root


async def _upload(client, job, uri, media, data, overwrite, progress):
    if job is not None:
        channel = {"data": data, "media": media}
        try:
            result = await run_transfer(job, channel, remefs_path=uri, overwrite=overwrite)
        finally:
            progress.update(channel.get("progress", {}))
    else:
        # Only a complete server receipt can confirm which writes were committed.
        progress["outcome"] = "unknown"
        reply = await client.post(
            "reme_upload",
            params={"remefs_path": uri, "overwrite": overwrite},
            headers={"Content-Type": media, "Content-Length": str(data.tell())},
            content=chunks(data),
        )
        reply.raise_for_status()
        result = Response.model_validate(reply.json())
        if "success" not in result.model_fields_set or result.success and not isinstance(result.answer, dict):
            raise ValueError("Invalid upload receipt")
        del progress["outcome"]
    if not result.success:
        progress.update(result.metadata.get("transfer", {}))
        raise TransferError(str(result.answer), progress)
    return {**result.answer, **progress}


async def _download(client, job, uri, data, limits):
    if job is not None:
        channel = {"data": data}
        result = await run_transfer(job, channel, remefs_path=uri)
        if not result.success:
            raise ValueError(result.answer)
        return channel["media"]
    async with client.stream("POST", "reme_download", json={"remefs_path": uri}) as reply:
        reply.raise_for_status()
        media = reply.headers["content-type"].split(";")[0]
        limit = limits.max_file_bytes if media == FILE else limits.max_total_write_bytes
        await collect_stream(reply.aiter_bytes(), data, limit, reply.headers.get("content-length"))
    return media


async def transfer(action, *, local_path, remefs_path, overwrite=False, client=None, job=None):
    if action not in {"upload", "download"} or (client is None) == (job is None):
        raise ValueError("Choose a transfer action and a running client or local Job")
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be a boolean")
    uri = str(RemePath.parse(remefs_path))
    progress = {"local_path": str(local_path), "remefs_path": uri}
    async with local_files(local_path) as (files, root):
        limits = files.call.limits
        try:
            async with asyncio.timeout(limits.max_timeout):
                with spool() as data:
                    if action == "upload":
                        media = await export(files, root, limits, data)
                        return await _upload(client, job, uri, media, data, overwrite, progress)
                    media = await _download(client, job, uri, data, limits)
                    await receive(files, root, media, data, overwrite, progress)
        except TransferError:
            raise
        except httpx.HTTPStatusError as exc:
            if exc.response.is_client_error or "outcome" not in progress:
                raise
            raise TransferError(str(exc), progress) from exc
        except Exception as exc:
            if "files_copied" not in progress and "outcome" not in progress:
                raise
            if action == "download" and "path" in progress:
                parts = RemePath.parse(progress["path"]).relative_to(root)
                progress["path"] = str(Path(local_path).joinpath(*parts))
            raise TransferError(str(exc) or type(exc).__name__, progress) from exc
    return progress
