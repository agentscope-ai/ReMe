"""Built-in administration steps."""

from .components import ManageComponentsStep
from .jobs import ManageJobsStep
from .plugins import ManagePluginsStep
from .service import ManageServiceStep
from .task import ManageTaskStep

__all__ = [
    "ManageComponentsStep",
    "ManageJobsStep",
    "ManagePluginsStep",
    "ManageServiceStep",
    "ManageTaskStep",
]
