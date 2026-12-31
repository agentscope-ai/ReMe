"""Per-invocation visibility and trusted Job arguments."""

from contextvars import ContextVar

from pydantic_core import from_json

tool_limits = ContextVar("reme_tool_limits", default={})


def current_run(ctx, *, limits=None):
    """Resolve a trusted batch without importing any concrete agent or collector."""
    if limits is None:
        limits = tool_limits.get()
    name = limits.get("_context_agent")
    run_id = limits.get("_context_run_id")
    if name is None and run_id is None:
        return None
    agent = ctx.app.loaded_component("context_agent", name)
    run = getattr(agent, "active", None)
    if run is None or run.run_id != run_id:
        raise PermissionError("Inactive context task")
    run.validate()
    return run


def decode_agent_array(value):
    """Unwrap one JSON array from a model and leave validation to the receiving field."""
    if not isinstance(value, str) or not value.lstrip().startswith("[") or not tool_limits.get().get("_agent_tool"):
        return value
    try:
        return from_json(value, allow_inf_nan=False)
    except ValueError:
        return value
