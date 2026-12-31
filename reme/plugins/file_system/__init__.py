"""File system operations and scoped read access."""

from .components.file_system import FileSystem
from .runtime import CallScope, ReadOnlyTree

__all__ = ["CallScope", "FileSystem", "ReadOnlyTree"]
