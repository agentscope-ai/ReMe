"""Authorized file metadata and mutation receipts."""

from dataclasses import dataclass, asdict
from datetime import datetime
from .file_path import RemePath
from .storage import BackendFileInfo, BackendMutationReceipt, WriteCondition
from .file_system_error import FileSystemError


@dataclass(frozen=True)
class FileInfo(BackendFileInfo):
    path: RemePath

    def as_dict(self):
        return asdict(self) | {"path": str(self.path)}


@dataclass(frozen=True)
class MutationReceipt(BackendMutationReceipt):
    changed_paths: tuple[RemePath, ...]

    def as_dict(self):
        return {
            "changed_paths": [str(path) for path in self.changed_paths],
            "version": self.version,
            "atomic": self.atomic,
        }


@dataclass(frozen=True)
class FileBlob:
    data: bytes
    version: str | None
    mtime: datetime | None


__all__ = ["FileInfo", "MutationReceipt", "FileBlob", "WriteCondition", "FileSystemError"]
