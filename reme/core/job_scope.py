"""Per-invocation visibility and trusted Job arguments."""

from contextlib import contextmanager
from contextvars import ContextVar

# Trusted adapters set the raw Job names visible in this individual invocation.
tool_scope = ContextVar("reme_tool_scope", default=None)


def tool_name(job_name: str) -> str:
    """Expose a namespaced tool while keeping the Job name for authorization."""
    return job_name if job_name.startswith("reme_") else f"reme_{job_name}"


def is_tool_job(job):
    """Jobs callable with JSON arguments through both MCP and embedded agents."""
    from ..jobs import BackgroundJob, StreamJob

    return not isinstance(job, (BackgroundJob, StreamJob))


def visible_jobs(context, *, tools_only=False):
    from ..jobs import BackgroundJob

    allowlist = context.app_config.service.jobs
    scope = tool_scope.get()
    for name, job in context.jobs.items():
        if not job.enabled or not job.enable_serve or isinstance(job, BackgroundJob):
            continue
        if allowlist is not None and name not in allowlist:
            continue
        if scope is not None and name not in scope:
            continue
        if tools_only and not is_tool_job(job):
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


def tool_parameters(job, injected: dict) -> dict:
    """Return a public input schema without mutating the Job declaration."""
    schema = dict(job.parameters or {})
    if "properties" in schema:
        schema["properties"] = {k: v for k, v in schema["properties"].items() if k not in injected}
    if "required" in schema:
        schema["required"] = [k for k in schema["required"] if k not in injected]
    return schema
