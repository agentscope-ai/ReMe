from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from ..schema import FlowError

MANAGEMENT = frozenset(
    f"builtin.{name}"
    for name in (
        "manage_service",
        "manage_task",
        "manage_jobs",
        "manage_plugins",
        "manage_components",
    )
)


@dataclass(frozen=True)
class Caller:
    subject: str = "local"
    protocol: str = "sdk"
    custom_route: bool = False


current_caller = ContextVar[Caller | None]("caller", default=None)
current_execution = ContextVar[dict | None]("execution", default=None)
_current_app = ContextVar("current_app", default=None)


def check_application(app):
    owner = _current_app.get()
    if app is not None and owner is not None and owner is not app:
        raise FlowError("forbidden", "A nested call cannot switch applications")


@contextmanager
def bind_caller(app, caller):
    """Bind the authenticated caller to one application for the duration of a call."""
    check_application(app)
    owner = _current_app.set(app)
    token = current_caller.set(caller)
    try:
        yield
    finally:
        current_caller.reset(token)
        _current_app.reset(owner)


def visible(app, caller, job):
    if not job.config.enabled:
        return False
    if not job.config.expose and caller.protocol not in {"sdk", "scheduler"}:
        return False
    return caller.protocol != "mcp" or job.name in app.runtime_plan.mcp_tools
