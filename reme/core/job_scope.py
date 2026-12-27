"""Per-invocation visibility and trusted Job arguments."""

from contextvars import ContextVar

from ..enumeration import ComponentEnum

tool_limits = ContextVar("reme_tool_limits", default={})


def current_run(ctx):
    """Resolve a trusted batch without importing any concrete agent or collector."""
    limits = tool_limits.get()
    name = limits.get("_context_agent")
    run_id = limits.get("_context_run_id")
    if name is None and run_id is None:
        return None
    agent = ctx.app.graph.items.get((ComponentEnum.CONTEXT_AGENT, name))
    run = agent.active if agent else None
    if run is None or run.run_id != run_id:
        raise PermissionError("Inactive context task")
    run.validate()
    return run


def tool_content(response, result_kind="auto"):
    """Render workspace tool text and any previews for an agent SDK."""
    import json

    from ..utils.execution import execution_data, tool_text

    if response.success and result_kind == "image":
        return None, [response.answer]
    text = response.answer if response.success else response.metadata.get("error", {}).get("message", response.answer)
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    data = execution_data(response.metadata) or {}
    if "exit_code" in data:
        text = tool_text(data)
    return text, data.get("images", []) if response.success else []
