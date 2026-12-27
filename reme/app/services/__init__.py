"""Embedded applications can use the CLI without importing the HTTP server."""

from typing import TYPE_CHECKING

from .auth import Access
from .cli import run_cli

__all__ = ["Access", "HttpService", "run_cli"]

if TYPE_CHECKING:
    from .http import HttpService
else:

    def __getattr__(name: str):
        if name == "HttpService":
            from .http import HttpService

            return HttpService
        raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(globals().keys() | set(__all__))
