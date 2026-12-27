from contextvars import ContextVar
from dataclasses import dataclass

MANAGEMENT = frozenset(
    f"builtin.{name}"
    for name in (
        "manage_service",
        "manage_task",
        "manage_jobs",
        "manage_plugins",
        "manage_components",
        "machine_status",
    )
)


@dataclass(frozen=True)
class Caller:
    subject: str = "local"
    protocol: str = "sdk"


current_caller = ContextVar[Caller | None]("caller", default=None)
current_execution = ContextVar[dict | None]("execution", default=None)


def visible(app, caller, job):
    if not job.config.enabled:
        return False
    if not job.config.expose and caller.protocol not in {"sdk", "scheduler"}:
        return False
    return caller.protocol != "mcp" or job.name in app.runtime_plan.mcp_tools
