"""Workspace, authorization and protocol types shared by ReMe plugins."""

from reme_app.schema import ViewImageResult

from .file_path import BackendPath, PathGrant, PathRestrictions, RemePath, RemeUri
from .file_system_error import FileSystemError
from .file_transfer import TransferRequest

__all__ = [
    "BackendPath",
    "FileSystemError",
    "PathGrant",
    "PathRestrictions",
    "RemePath",
    "RemeUri",
    "TransferRequest",
    "ViewImageResult",
]
