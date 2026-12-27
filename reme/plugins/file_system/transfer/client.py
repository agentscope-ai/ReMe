"""Client-owned disk selection for local and remote file transfers."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import httpx

from reme.app import FlowError, Response
from reme.core.constants import FILE_TRANSFER_JOBS
from reme.core.prompt import PromptHandler
from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.core.schema.file_transfer import TransferRequest

from .. import CallScope, FileSystem
from ..components.storage import LocalStorage
from ..runtime.records import writable
from .files import export, receive
from .stream import FILE, chunks, collect_stream, run_transfer, spool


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
    def paths(self):
        return replace(super().paths, workspace=self._anchor)


@asynccontextmanager
async def local_files(local_path, *, write: bool):
    path = Path(local_path)
    if not path.is_absolute() or not path.name or ".." in path.parts:
        raise ValueError("local_path must name an absolute file or directory")
    # Pinned directory traversal rejects symlinks in every path component.
    root = RemePath(tuple(path.parts[1:]))
    scope = writable(root) if write else CallScope(read_paths=[root])
    async with _ClientDisk(path) as storage, FileSystem(storage=storage) as fs, fs.files(scope=scope) as files:
        yield files, root


class TransferTool:
    """Bind a disk grant to a local Job or the HTTP client on the agent machine."""

    def __init__(self, job, directory: Path):
        self.name = job.name
        self.full_name = job.full_name
        self.directory = directory
        self.job = job
        self.config = job.config
        self.prompt = PromptHandler.for_class(TransferTool, job.app.config.language)
        grant = self.prompt.prompt_format("grant", directory=directory)
        self.description = f"{job.description}\n\n{grant}".strip()

    def schema(self):
        model = TransferRequest.model_json_schema()
        for field, schema in model["properties"].items():
            schema["description"] = self.prompt.get_prompt(f"{field}_description")
        return model

    async def __call__(self, **arguments):
        try:
            if not self.config.enabled:
                raise ValueError(f"Job is unavailable as a transfer tool: {self.name}")
            request = TransferRequest.model_validate(arguments)
            path = Path(request.local_path)
            if not path.is_absolute() or ".." in path.parts or not path.is_relative_to(self.directory):
                raise ValueError("local_path is outside the authorized transfer directory")
            workspace = self.job.app.paths.workspace
            if path.is_relative_to(workspace) or workspace.is_relative_to(path):
                raise ValueError("Use remefs_path to access the workspace")

            async def run(**params):
                return await self.job.app.job_manager.call_visible(self.job, params, self.job.app._caller())

            receipt = await transfer(FILE_TRANSFER_JOBS[self.full_name], job=run, **request.model_dump())
            return Response(answer=receipt)
        except (ValueError, OSError, FileSystemError, httpx.HTTPError) as exc:
            return Response().fail(FlowError("transfer_failed", str(exc)))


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
            "/jobs/file-system.upload",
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
        raise TransferError(result.metadata["error"]["message"], progress)
    return {**result.answer, **progress}


async def _download(client, job, uri, data, limits):
    if job is not None:
        channel = {"data": data}
        result = await run_transfer(job, channel, remefs_path=uri)
        if not result.success:
            raise ValueError(result.metadata["error"]["message"])
        return channel["media"]
    async with client.stream("POST", "/jobs/file-system.download", json={"remefs_path": uri}) as reply:
        reply.raise_for_status()
        media = reply.headers["content-type"].split(";")[0]
        limit = limits.max_file_bytes if media == FILE else limits.max_total_write_bytes
        await collect_stream(reply.aiter_bytes(), data, limit, reply.headers.get("content-length"))
    return media


async def transfer(action, *, local_path, remefs_path, overwrite=False, client=None, job=None):
    if action not in FILE_TRANSFER_JOBS.values() or (client is None) == (job is None):
        raise ValueError("Choose a transfer action and a running client or local Job")
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be a boolean")
    uri = str(RemePath.parse(remefs_path))
    progress = {"local_path": str(local_path), "remefs_path": uri}
    async with local_files(local_path, write=action == "download") as (files, root):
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
