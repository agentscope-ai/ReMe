"""Import built-in component packages before freezing the registry."""

from . import agent, client, connector, context_agent, file_system, inbox, index, location, search, speech, storage

__all__ = [
    "agent",
    "client",
    "connector",
    "context_agent",
    "file_system",
    "inbox",
    "index",
    "location",
    "search",
    "speech",
    "storage",
]
