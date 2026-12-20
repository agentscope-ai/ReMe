"""Client components. Keep one-shot loopback requests independent of the full clients."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import BaseClient
    from .http import HttpClient
    from .mcp import MCPClient

__all__ = ["BaseClient", "HttpClient", "MCPClient"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = {"BaseClient": "base", "HttpClient": "http", "MCPClient": "mcp"}[name]
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
