"""Plugin discovery, manifest inspection and scoped activation."""

from .discovery import discover
from .manager import PluginManager
from .manifest import manifest as read_manifest

__all__ = ["PluginManager", "discover", "read_manifest"]
