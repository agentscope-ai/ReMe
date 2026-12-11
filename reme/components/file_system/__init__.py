"""File-native operations and restricted command execution."""

from ._core.context import CallScope
from .base import BaseFileSystem
from .local import LocalFileSystem

__all__ = ["BaseFileSystem", "LocalFileSystem", "CallScope"]
