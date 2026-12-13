"""ReMe application and built-in backends."""

from ._version import __version__
from . import config
from . import constants
from . import enumeration
from . import schema
from . import components
from . import jobs
from . import steps
from . import services
from . import utils
from .core.application import Application
from .core.registry import R as _R
from .plugin import Backend, Plugin

# Each application extends its own copy of the completed built-in registry.
_R.freeze()

__all__ = [
    "__version__",
    "Application",
    "Backend",
    "Plugin",
    # submodules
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
