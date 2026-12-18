"""Public application API. A remote CLI invocation needs no local application."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._version import __version__

if TYPE_CHECKING:
    from .core.application import Application
    from .plugin import Backend, Plugin

__all__ = [
    "__version__",
    "Application",
    "Backend",
    "Plugin",
    "config",
    "constants",
    "enumeration",
    "schema",
    "components",
    "jobs",
    "steps",
    "services",
    "utils",
]


def __getattr__(name):
    if name in ("Application", "Backend", "Plugin"):
        source = ".core.application" if name == "Application" else ".plugin"
        value = getattr(import_module(source, __name__), name)
    elif name in __all__:
        value = import_module("." + name, __name__)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
