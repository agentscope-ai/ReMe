"""Receive one immutable connector package at an explicit workspace-relative path."""

from hashlib import file_digest
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict
from starlette.formparsers import MultiPartException, MultiPartParser

from ...constants import DEFAULT_MAX_FILE_BYTES
from ...utils.files.file_sync import sync_directory, sync_file
from ...utils.files.workspace_files import WorkspaceFiles
from ...schema.event import Event
from ...schema.resource_metadata import RESOURCE_METADATA_FILENAME, ResourceMetadata
from ...utils.async_utils import complete_in_thread
from ...utils.files.path_lock import get_path_lock

_MAX_PACKAGE_BYTES = 4 * DEFAULT_MAX_FILE_BYTES


class _PackageForm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    metadata: str
    files: list[UploadFile]


def _matches(files, target, metadata, uploads):
    if not target.is_dir():
        return False
    try:
        saved = files.read_json(target / RESOURCE_METADATA_FILENAME, None)
        if ResourceMetadata.model_validate(saved) != metadata:
            return False
    except ValueError:
        return False
    for name, upload in uploads.items():
        path = files.checked(target / name)
        if not path.is_file():
            return False
        with path.open("rb") as existing:
            if file_digest(existing, "sha256").digest() != file_digest(upload.file, "sha256").digest():
                return False
    return True


def _publish(files, target, metadata, uploads):
    """Stage on the destination filesystem and publish a complete directory by rename."""
    if target.exists():
        if _matches(files, target, metadata, uploads):
            return
        raise HTTPException(409, "Resource package conflicts with existing content")
    files.checked(target.parent).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".upload-") as temporary:
        stage = Path(temporary)
        for name, upload in uploads.items():
            path = files.checked(stage / name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                copyfileobj(upload.file, output, 1024 * 1024)
                output.flush()
                sync_file(output.fileno())
            sync_directory(path.parent)
        manifest = metadata.model_dump(mode="json", exclude_none=True)
        files.write_json(stage / RESOURCE_METADATA_FILENAME, manifest)
        os.rename(stage, files.checked(target))
        sync_directory(target.parent)


def register_resource_upload(api: FastAPI, workspace: Path):
    """Install the authenticated HTTP binary route alongside ordinary JSON jobs."""
    from ...steps.file_io._path import validate_filename_component

    files = WorkspaceFiles(workspace)

    body = {"required": True, "content": {"multipart/form-data": {"schema": _PackageForm.model_json_schema()}}}

    @api.post("/files", openapi_extra={"requestBody": body})
    async def upload(request: Request, action: Literal["resource"]):
        del action  # FastAPI validates the operation before reading the request body.
        size = 0

        async def bounded_body():
            nonlocal size
            async for part in request.stream():
                size += len(part)
                if size > _MAX_PACKAGE_BYTES:
                    raise MultiPartException("Resource package exceeds the byte limit")
                yield part

        if request.headers.get("content-type", "").partition(";")[0].lower() != "multipart/form-data":
            raise HTTPException(415, "Expected multipart/form-data")
        parser = MultiPartParser(request.headers, bounded_body(), max_files=4096, max_fields=2)
        try:
            form = await parser.parse()
        except MultiPartException as exc:
            raise HTTPException(413 if size > _MAX_PACKAGE_BYTES else 422, exc.message) from exc
        except ValueError as exc:
            raise HTTPException(422, "Invalid multipart body") from exc
        try:
            if len(form.getlist("path")) != 1 or len(form.getlist("metadata")) != 1:
                raise ValueError("Expected one path and one metadata field")
            package = _PackageForm.model_validate({**form, "files": form.getlist("files")})
            Event.validate_paths([package.path])
            target = files.path(package.path)
            metadata = ResourceMetadata.model_validate_json(package.metadata)
            uploads = {}
            for part in package.files:
                if not part.filename or not part.size or part.size > DEFAULT_MAX_FILE_BYTES:
                    raise ValueError("Invalid resource file")
                if part.filename in uploads:
                    raise ValueError("Duplicate file")
                uploads[part.filename] = part
            if uploads.keys() != {entry.path for entry in metadata.files}:
                raise ValueError("Files differ from the manifest")
            for relative in (package.path, *uploads):
                if any(part.startswith(".") or validate_filename_component(part) for part in Path(relative).parts):
                    raise ValueError("Invalid resource path")
            async with await get_path_lock(target):
                await complete_in_thread(_publish, files, target, metadata, uploads)
            return {"path": target.relative_to(files.workspace).as_posix()}
        except (ValueError, TypeError, NotADirectoryError, FileExistsError, IsADirectoryError) as exc:
            raise HTTPException(422, "Invalid resource package") from exc
        finally:
            await form.close()
