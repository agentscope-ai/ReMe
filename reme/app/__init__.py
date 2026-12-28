"""Application framework shared by ReMe and other Python applications.

The framework ships with ReMe while the APIs evolve together. Keep dependencies
inside this package, apart from the distribution version, so the framework can
be extracted later without bringing in ReMe application code or plugins.
"""

from .config.plan import RuntimePlan
from .core import Application, BaseComponent, Ref, RuntimeContext
from .core.registry import Registry, register
from .jobs import BaseJob
from .schema import FlowError, Request, Response, RuntimeConfig, Settings, StreamChunk, Workspace
from .steps import BaseStep
from .task import BaseTask, TaskContext

__all__ = [
    "Application",
    "BaseComponent",
    "BaseJob",
    "BaseStep",
    "BaseTask",
    "FlowError",
    "Ref",
    "Request",
    "Response",
    "RuntimeConfig",
    "RuntimeContext",
    "RuntimePlan",
    "Registry",
    "Settings",
    "StreamChunk",
    "TaskContext",
    "Workspace",
    "register",
]
