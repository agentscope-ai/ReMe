"""Scoped access to workspace files."""

from .context import CallScope
from .files import ReadOnlyTree

__all__ = ["CallScope", "ReadOnlyTree"]
