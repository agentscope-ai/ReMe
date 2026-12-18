"""Application hosts, loaded independently of the CLI."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import BaseService, create_service
    from .http import HttpService
    from .mcp import MCPService

__all__ = ["BaseService", "HttpService", "MCPService", "create_service"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = {"HttpService": ".http", "MCPService": ".mcp"}.get(name, ".base")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
