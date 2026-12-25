"""Client-owned disk selection for local and remote file transfers."""

import asyncio
import json
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import httpx

from ...constants import FILE_TRANSFER_JOBS
from ...core.job_scope import is_tool_job
from ...schema.file_path import RemePath
from ...schema.file_system_error import FileSystemError
from ...schema.file_transfer import TransferRequest
from ...schema.response import Response
from ...utils.prompt import PromptHandler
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


class _ClientDisk(LocalStorage):
    """Client-selected paths use the drive root and have no ReMe workspace directories."""

    def __init__(self, path: Path):
        super().__init__()
        self._anchor = Path(path.anchor)
        self._reserved = ()

    @property
    def workspace_path(self) -> Path:
        return self._anchor


@asynccontextmanager
async def local_files(local_path):
    path = Path(local_path)
    if not path.is_absolute() or not path.name or ".." in path.parts:
        raise ValueError("local_path must name an absolute file or directory")
    # Pinned directory traversal rejects symlinks in every path component.
    root = RemePath(tuple(path.parts[1:]))
    async with _ClientDisk(path) as storage:
        async with FileSystem(storage=storage) as fs:
            # Parent creation may traverse missing ancestors; all targets are
            # constructed from the client's chosen path and validated members.
            scope = CallScope(read_paths=[RemePath()], write_paths=[RemePath()])
            async with fs.files(scope=scope) as files:
                yield files, root


class TransferTool:
    """Bind a disk grant to a local Job or the HTTP client on the agent machine."""

    result_kind = "auto"
    single_step = None

    def __init__(
        self,
        name: str,
        directory: Path,
        *,
        job=None,
        client: httpx.AsyncClient | None = None,
        description: str = "",
        language: str = "",
    ):
        self.name = name
        self.directory = directory
        self.job = job
        self.client = client
        if job is not None:
            description, language = job.description, job.language
        prompt = PromptHandler.for_class(TransferTool, language)
        self.parameters = TransferRequest.model_json_schema()
        for field, schema in self.parameters["properties"].items():
            schema["description"] = prompt.get_prompt(f"{field}_description")
        grant = prompt.prompt_format("grant", directory=directory)
        self.description = f"{description}\n\n{grant}".strip()

    @property
    def enabled(self) -> bool:
        return self.job.enabled if self.job is not None else self.client is not None

    @property
    def exposure(self) -> str:
        return self.job.exposure if self.job is not None else "tool"

    @property
    def backend(self) -> str:
        return self.job.backend if self.job is not None else "base"

    async def __call__(self, **arguments):
        # tool_arguments has already rejected caller-supplied private fields.
        trusted = {k: arguments.pop(k) for k in list(arguments) if k.startswith("_")}
        try:
            if not is_tool_job(self):
                raise ValueError(f"Job is unavailable as a transfer tool: {self.name}")
            request = TransferRequest.model_validate(arguments)
            path = Path(request.local_path)
            if not path.is_absolute() or ".." in path.parts or not path.is_relative_to(self.directory):
                raise ValueError("local_path is outside the authorized transfer directory")
            if self.job is not None:
                workspace = self.job.workspace_path
                if path.is_relative_to(workspace) or workspace.is_relative_to(path):
                    raise ValueError("Use remefs_path to access the workspace")
            job = partial(self.job, **trusted) if self.job is not None else None
            receipt = await transfer(self.name, job=job, client=self.client, **request.model_dump())
            return Response(answer=receipt)
        except (ValueError, OSError, FileSystemError, httpx.HTTPError) as exc:
            return Response(success=False, answer=str(exc))


def transfer_directory(directory: str | Path) -> Path:
    """Require an explicit absolute directory. The disk backend rejects symlink traversal."""
    path = Path(directory)
    if not path.is_absolute() or ".." in path.parts or not path.name or not path.is_dir():
        raise ValueError("transfer_dir must be an existing absolute directory below the filesystem root")
    return path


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
            "upload",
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
    async with client.stream("POST", "download", json={"remefs_path": uri}) as reply:
        reply.raise_for_status()
        media = reply.headers["content-type"].split(";")[0]
        limit = limits.max_file_bytes if media == FILE else limits.max_total_write_bytes
        await collect_stream(reply.aiter_bytes(), data, limit, reply.headers.get("content-length"))
    return media


async def transfer(action, *, local_path, remefs_path, overwrite=False, client=None, job=None):
    if action not in FILE_TRANSFER_JOBS or (client is None) == (job is None):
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
