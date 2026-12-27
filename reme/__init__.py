"""ReMe and the framework primitives used by its plugins."""

from typing import TYPE_CHECKING

from ._version import __version__
from .app import (
    Application,
    BaseComponent,
    BaseStep,
    Ref,
    Request,
    Response,
    Settings,
    register,
)

if TYPE_CHECKING:
    from .application import ReMe


def __getattr__(name):
    if name == "ReMe":
        from .application import ReMe

        return ReMe
    raise AttributeError(name)


__all__ = [
    "__version__",
    "Application",
    "BaseComponent",
    "BaseStep",
    "ReMe",
    "Ref",
    "Request",
    "Response",
    "Settings",
    "register",
]
