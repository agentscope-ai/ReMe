"""Build and invoke the tools explicitly granted to one agent."""

from contextvars import ContextVar

from pydantic import TypeAdapter

from reme.core.job_scope import tool_limits
from reme.core.schema.file_path import RemeUri

_ALLOWED_PATHS = TypeAdapter(list[RemeUri])
agent_tools = ContextVar("reme_agent_tools", default=None)


def private_argument(name: str) -> bool:
    return name.startswith("_")


def tool_name(job_name: str) -> str:
    """Expose a namespaced tool while keeping the Job name for authorization."""
    if job_name.startswith("reme_"):
        raise ValueError(f"Use a Job name without the reserved reme_ prefix: {job_name!r}")
    return f"reme_{job_name}"


def configured_job_arguments(options: dict | None) -> dict:
    """Only path limits can be configured in advance among private runtime arguments."""
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("injected_job_kwargs must be a mapping")
    for name in options:
        if not isinstance(name, str) or (private_argument(name) and name != "_allowed_paths"):
            raise ValueError(f"Invalid injected Job argument: {name!r}")
    if options.get("_allowed_paths") is not None:
        _ALLOWED_PATHS.validate_python(options["_allowed_paths"], strict=True)
    return options.copy()


def tool_arguments(arguments: dict, injected: dict, *, owner: str = "the agent") -> dict:
    """Keep transport-owned values private and reject attempts to override them."""
    if any(map(private_argument, arguments)):
        raise ValueError("Private tool arguments cannot be supplied by the caller")
    if conflicts := sorted(injected.keys() & arguments.keys()):
        names = ", ".join(conflicts)
        raise ValueError(f"{names} injected by {owner} and cannot be provided by the caller")
    return {**arguments, **injected}


async def invoke_tool(job, arguments, injected, names, *, owner="the agent"):
    """Use the selected tool set and keep trusted batch identity out of request models."""
    if job.name not in names:
        raise PermissionError("Tool is not authorized for this agent")
    kwargs = tool_arguments(arguments, injected, owner=owner)
    limits = {k: kwargs.pop(k) for k in list(kwargs) if private_argument(k)}
    limits["_agent_tool"] = True
    token = tool_limits.set(limits)
    try:
        from reme.plugins.file_system.transfer.client import TransferTool

        if not job.config.enabled:
            raise PermissionError("Tool is disabled")
        if isinstance(job, TransferTool):
            return await job(**kwargs)
        return await job.app.job_manager.call_visible(job, kwargs, job.app._caller())
    finally:
        tool_limits.reset(token)


def agent_tool_definition(job, injected: dict) -> tuple[str, dict]:
    """Use the published input model, hiding only fixed values supplied by this session."""
    schema = job.schema()
    for name in injected:
        if name in schema.get("properties", {}):
            del schema["properties"][name]
            if name in schema.get("required", []):
                schema["required"].remove(name)
    description = job.description
    if job.full_name == "context-agent.read_inbox" and (agent := agent_tools.get()):
        from reme.core.prompt import PromptHandler

        from ..steps.read_inbox import ReadInboxStep

        step = ReadInboxStep()
        step.prompt = PromptHandler.for_class(ReadInboxStep, job.app.config.language)
        description = step.get_description(agent)
    return description, schema
