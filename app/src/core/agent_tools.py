"""Bind a Job to one invocation before an SDK can dispatch it from another thread."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .access import Caller, bind_caller

if TYPE_CHECKING:
    from ..components.agent_wrapper import BaseAgentWrapper
    from ..jobs.job import Job
    from ..schema import Response

__all__ = [
    "BoundTool",
    "configured_job_arguments",
    "resolve_job_tools",
    "tool_content",
    "tool_name",
]


def configured_job_arguments(options):
    if options is None:
        return {}
    if not isinstance(options, dict) or not all(isinstance(k, str) for k in options):
        raise ValueError("injected_job_kwargs must be a mapping with string keys")
    return options.copy()


def resolve_job_tools(names, jobs, path):
    """Check tool grants and preserve the first occurrence of each Job."""
    resolved = list(dict.fromkeys(names))
    if unknown := set(resolved) - jobs.keys():
        raise ValueError(f"{path}.job_tools: unknown Jobs {sorted(unknown)}")
    return resolved


@dataclass(frozen=True, kw_only=True)
class BoundTool:
    """One Job grant. Applications may specialize its description, parameters and handler."""

    job: Job
    wrapper: BaseAgentWrapper
    caller: Caller
    description: str
    parameters: dict
    handler: Callable[[Callable[..., Awaitable[Response]], dict], Awaitable[Response]] | None = None
    _fixed: dict
    _expired: asyncio.Event

    @property
    def name(self):
        return self.job.name

    @property
    def full_name(self):
        return self.job.full_name

    @property
    def config(self):
        return self.job.config

    @property
    def injected_job_kwargs(self) -> dict:
        """Return an independent copy of the arguments bound for this turn."""
        return deepcopy(self._fixed)

    def schema(self) -> dict:
        """Hide injected fields even when the application replaces the input schema."""
        return _visible_parameters(self.parameters, self._fixed)

    def _check_authorized(self) -> None:
        if self._expired.is_set():
            raise PermissionError("Tool authorization expired")
        if not self.config.enabled:
            raise PermissionError("Tool is not authorized for this agent")

    async def _call_job(self, **kwargs) -> Response:
        # A handler may await other work before it dispatches the Job.
        self._check_authorized()
        if any(k.startswith("_") for k in kwargs):
            raise ValueError("Private tool arguments require an application handler")
        return await self.job.app.job_manager.call_visible(self.job, kwargs, self.caller)

    async def invoke(self, arguments: dict) -> Response:
        """Check the grant before running any application code on behalf of the SDK."""
        self._check_authorized()
        if any(not isinstance(k, str) or k.startswith("_") for k in arguments):
            raise ValueError("Private tool arguments cannot be supplied by the caller")
        if conflicts := sorted(self._fixed.keys() & arguments.keys()):
            raise ValueError(f"{', '.join(conflicts)} injected by the agent and cannot be provided by the caller")
        with bind_caller(self.job.app, self.caller):
            params = {**arguments, **self.injected_job_kwargs}
            if self.handler is None:
                return await self._call_job(**params)
            return await self.handler(self._call_job, params)


def tool_name(tool: BoundTool):
    job = tool.job
    prefix = f"{job.app.app_name}_"
    if job.name.startswith(prefix):
        raise ValueError(f"Use a Job name without the reserved {prefix} prefix: {job.name!r}")
    return prefix + job.name


def _visible_parameters(parameters, injected):
    """Never advertise fixed arguments to the model or edit the shared Job schema."""
    schema = deepcopy(parameters)
    branches = [schema]
    for item in schema.get("oneOf", []) + schema.get("anyOf", []):
        ref = item.get("$ref", "").removeprefix("#/$defs/")
        branches.append(schema.get("$defs", {}).get(ref, item))
    for branch in branches:
        for name in injected:
            branch.get("properties", {}).pop(name, None)
            if name in branch.get("required", []):
                branch["required"].remove(name)
    return schema


def tool_content(response):
    """Return text and previews, allowing the host to render application-specific results."""
    if content := response.metadata.get("tool_content"):
        return content
    text = response.answer if response.success else response.metadata.get("error", {}).get("message", response.answer)
    return text if isinstance(text, str) else json.dumps(text, ensure_ascii=False), []
