"""Reusable application components."""

from importlib import import_module

__all__ = [
    "agent",
    "client",
    "connector",
    "context_agent",
    "file_system",
    "inbox",
    "index",
    "storage",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return import_module("." + name, __name__)
