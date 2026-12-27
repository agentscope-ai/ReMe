"""CLI and HTTP service entry points."""

from typing import TYPE_CHECKING

from .auth import Access
from .cli import run_cli

if TYPE_CHECKING:
    from .http import HttpService

__all__ = ["Access", "HttpService", "run_cli"]


def __dir__() -> list[str]:
    return sorted(globals().keys() | set(__all__))


def __getattr__(name: str):
    # Keep FastAPI and Starlette out of embedded jobs and local CLI imports.
    if name == "HttpService":
        from .http import HttpService

        return HttpService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
