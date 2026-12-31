"""Client-owned disk selection for local and remote file transfers."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import httpx

from reme_app import FlowError, Response
from reme_app.utils import PromptHandler
from reme.core.schema import FileSystemError, RemePath, TransferRequest
from reme.core.schema.file_transfer import FILE_TRANSFER_JOBS

from .. import CallScope, FileSystem
from ..components.storage import LocalStorage
from ..runtime.records import writable
from ..schema.storage_config import LocalStorageConfig
from .files import export, receive
from .stream import FILE, chunks, collect_stream, run_transfer, spool


class TransferError(ValueError):
    """Transfer failure with the progress known to the client at the time of failure."""

    def __init__(self, message, progress):
        self.progress = dict(progress)
        super().__init__(json.dumps({"error": message, "progress": self.progress}, ensure_ascii=False))


class _ClientDiskConfig(LocalStorageConfig):
    anchor: Path


class _ClientDisk(LocalStorage):
    """Client-selected paths use the drive root and have no ReMe workspace directories."""

    settings_model = _ClientDiskConfig

    def _private_roots(self):
        return ()

    @property
    def paths(self):
        return replace(super().paths, workspace=self.settings.anchor)


@asynccontextmanager
async def local_files(local_path, *, write: bool):
    path = Path(local_path)
    if not path.is_absolute() or not path.name or ".." in path.parts:
        raise ValueError("local_path must name an absolute file or directory")
    # Pinned directory traversal rejects symlinks in every path component.
    root = RemePath(tuple(path.parts[1:]))
    scope = writable(root) if write else CallScope(read_paths=[root])
    storage = _ClientDisk(settings={"anchor": Path(path.anchor)})
    async with storage, FileSystem(refs={"storage": storage}) as fs, fs.files(scope=scope) as files:
        yield files, root


def transfer_schema(prompt: PromptHandler) -> dict:
    """Describe client-side transfer arguments without binding a local directory."""
    model = TransferRequest.model_json_schema()
    for field, schema in model["properties"].items():
        schema["description"] = prompt.get_prompt(f"{field}_description")
    return model


class TransferTool:
    """Apply the local disk grant when an agent calls a transfer Job."""

    def __init__(self, job, directory: Path):
        self.directory = directory
        self.job = job
        self.prompt = PromptHandler.for_class(TransferTool, job.app.config.language)
        grant = self.prompt.prompt_format("grant", directory=directory)
        self.description = f"{job.description}\n\n{grant}".strip()

    def schema(self):
        return transfer_schema(self.prompt)

    async def __call__(self, call, arguments):
        try:
            request = TransferRequest.model_validate(arguments)
            path = Path(request.local_path)
            if not path.is_absolute() or ".." in path.parts or not path.is_relative_to(self.directory):
                raise ValueError("local_path is outside the authorized transfer directory")
            workspace = self.job.app.paths.workspace
            if path.is_relative_to(workspace) or workspace.is_relative_to(path):
                raise ValueError("Use remefs_path to access the workspace")

            receipt = await transfer(FILE_TRANSFER_JOBS[self.job.full_name], job=call, **request.model_dump())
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
            "/jobs/upload",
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
    async with client.stream("POST", "/jobs/download", json={"remefs_path": uri}) as reply:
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
