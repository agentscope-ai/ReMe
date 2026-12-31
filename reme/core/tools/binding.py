"""Apply ReMe workspace grants and batch scope to agent Jobs."""

from copy import deepcopy
from dataclasses import replace

from pydantic import TypeAdapter

from reme_app.core import BoundTool
from reme_app.core.agent_tools import configured_job_arguments

from ..schema import PathRestrictions, RemeUri
from ..schema.file_transfer import FILE_TRANSFER_JOBS
from .scope import current_run, tool_limits

_ALLOWED_PATHS = TypeAdapter(list[RemeUri])
_FILE_INPUT_JOB = "file-system.shell"


def validate_job_arguments(options):
    arguments = configured_job_arguments(options)
    for name in arguments:
        if name.startswith("_") and name != "_allowed_paths":
            raise ValueError(f"Invalid injected Job argument: {name!r}")
    if arguments.get("_allowed_paths") is not None:
        _ALLOWED_PATHS.validate_python(arguments["_allowed_paths"], strict=True)
    return arguments


def input_file_limits(agent, allowed):
    """Apply explicit path grants before the model sees temporary file metadata."""
    job = agent.tool(_FILE_INPUT_JOB)
    if job is None:
        return ()
    defaults = agent.agent_wrapper.settings.injected_job_kwargs or {}
    limits = (binding.get("settings", {}).get("allowed_paths") for binding in job.config.bindings())
    return PathRestrictions.combine(allowed, defaults.get("_allowed_paths"), *limits)


def bind_job(tool: BoundTool) -> BoundTool:
    """Bind ReMe batch, file and transfer permissions before the SDK runs."""
    from ..services.output import file_tool_content

    job = tool.job
    wrapper = tool.wrapper
    run = current_run(job, limits=tool.injected_job_kwargs)
    if run and job.full_name == "app.read_inbox":
        from reme.plugins.context.steps.read_inbox import ReadInboxStep

        tool = replace(tool, description=ReadInboxStep.description_for(run))

    transfer = None
    if action := FILE_TRANSFER_JOBS.get(job.full_name):
        from reme.plugins.file_system.transfer.client import TransferTool, transfer_directory

        directory = job.app.config.transfer_dirs.get(wrapper.name)
        # The base wrapper has no sandbox setting.
        read_only = getattr(wrapper.settings, "sandbox", None) == "read-only"
        if not directory or (action == "download" and read_only):
            raise ValueError(f"Transfer tool unavailable: {job.name}")
        transfer = TransferTool(job, transfer_directory(directory))
        tool = replace(tool, description=transfer.description, parameters=transfer.schema())

    allowed = deepcopy((wrapper.settings.injected_job_kwargs or {}).get("_allowed_paths"))
    files = run.files if run and job.full_name == _FILE_INPUT_JOB else None
    batch = run.agent.tool_limits(run, job.full_name) if run else {}
    allowed = PathRestrictions.combine(allowed, batch.get("_allowed_paths"))

    async def invoke(call, arguments):
        limits = {k: arguments.pop(k) for k in list(arguments) if k.startswith("_")}
        if allowed is not None:
            limits["_allowed_paths"] = PathRestrictions.combine(allowed, limits.get("_allowed_paths"))
        if files is not None:
            limits["_files"] = files
        token = tool_limits.set({**batch, **limits, "_agent_tool": True})
        try:
            result = await transfer(call, arguments) if transfer else await call(**arguments)
            if content := file_tool_content(job, result):
                result.metadata["tool_content"] = content
            return result
        finally:
            tool_limits.reset(token)

    return replace(tool, handler=invoke)
