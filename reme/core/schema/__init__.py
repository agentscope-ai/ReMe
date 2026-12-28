"""Workspace and protocol types shared by the ReMe host and its plugins."""

from .file_path import BackendPath, RemePath, RemeUri
from .file_system_error import FileSystemError
from .image import ViewImageResult

__all__ = ["BackendPath", "FileSystemError", "RemePath", "RemeUri", "ViewImageResult"]
