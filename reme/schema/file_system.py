"""Authorized reads and committed mutations."""

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256

from .file_path import RemePath
from .storage import FileStat, BackendMutationReceipt, WriteCondition, content_token
from .file_system_error import FileSystemError


@dataclass(frozen=True)
class MutationReceipt(BackendMutationReceipt):
    changed_paths: tuple[RemePath, ...]


@dataclass(frozen=True)
class FileBlob:
    stat: FileStat[RemePath]
    data: bytes

    @classmethod
    def from_bytes(cls, path, data, token=None):
        return cls(FileStat(path, "file", len(data), change_token=token), data)

    @cached_property
    def content_hash(self):
        return sha256(self.data).hexdigest()

    @property
    def change_token(self):
        # This content condition is valid only after a complete read. Never put it in stat.
        return self.stat.change_token or content_token(len(self.data), self.content_hash)


__all__ = ["FileStat", "MutationReceipt", "FileBlob", "WriteCondition", "FileSystemError"]
