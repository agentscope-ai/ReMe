"""Per-invocation visibility and trusted Job arguments."""

from contextlib import contextmanager
from contextvars import ContextVar

from ..constants import FILE_TRANSFER_JOBS

# Trusted adapters set the tool names visible in this individual invocation.
tool_scope = ContextVar("reme_tool_scope", default=None)


def is_tool_job(job):
    """Jobs callable with JSON arguments through both MCP and embedded agents."""
    from ..components.job import BackgroundJob, StreamJob

    return not isinstance(job, (BackgroundJob, StreamJob)) and job.name not in FILE_TRANSFER_JOBS


def visible_jobs(context, service=None, *, tools_only=False):
    from ..components.job import BackgroundJob

    service = context.service if service is None else service
    allowlist = getattr(service, "jobs", None)
    scope = tool_scope.get()
    for name, job in context.jobs.items():
        if not job.enabled or not job.enable_serve or isinstance(job, BackgroundJob):
            continue
        if allowlist is not None and name not in allowlist:
            continue
        if scope is not None and name not in scope:
            continue
        if (tools_only or getattr(service, "backend", None) == "mcp") and not is_tool_job(job):
            continue
        yield name


@contextmanager
def service_tool_scope(registered_names):
    """Grant nested calls only tools actually registered on this transport."""
    if registered_names is None:
        yield
        return
    parent = tool_scope.get()
    names = frozenset(registered_names) if parent is None else parent.intersection(registered_names)
    token = tool_scope.set(names)
    try:
        yield
    finally:
        tool_scope.reset(token)


def tool_arguments(arguments: dict, injected: dict, *, owner: str = "the agent") -> dict:
    """Keep transport-owned values private and reject attempts to override them."""
    if any(k.startswith("_") or k in {"stop_event", "stream_queue", "response"} for k in arguments):
        raise ValueError("Private tool arguments cannot be supplied by the caller")
    if conflicts := sorted(injected.keys() & arguments.keys()):
        names = ", ".join(conflicts)
        raise ValueError(f"{names} injected by {owner} and cannot be provided by the caller")
    return {**arguments, **injected}


def tool_parameters(parameters: dict | None, injected: dict) -> dict:
    """Return a public input schema without mutating the Job declaration."""
    schema = dict(parameters or {})
    if "properties" in schema:
        schema["properties"] = {k: v for k, v in schema["properties"].items() if k not in injected}
    if "required" in schema:
        schema["required"] = [k for k in schema["required"] if k not in injected]
    return schema
