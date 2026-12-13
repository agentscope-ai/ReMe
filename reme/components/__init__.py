"""Import built-in component packages before freezing the registry."""

from . import agent, client, file_system, index, location, search, speech, storage

__all__ = ["agent", "client", "file_system", "index", "location", "search", "speech", "storage"]
