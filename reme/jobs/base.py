"""Shared Job validation, Step resolution and invocation tracking."""

import asyncio
from abc import abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ..core.component import BaseComponent
from ..core.context import ApplicationContext, RuntimeContext, _current_job_execution
from ..core.registry import resolve_step
from ..enumeration import ComponentEnum
from ..schema import ComponentConfig, JobConfig, JobExecutionStatus, Response
from ..schema.file_path import PathRestrictions

if TYPE_CHECKING:
    from ..steps import BaseStep

StepSpec = tuple[type["BaseStep"], dict]


def _exception_chain(exc: BaseException):
    """Walk explicit causes or unsuppressed contexts without following cycles."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None


def _describe_exception(exc: BaseException) -> str:
    """Render an exception and its causes without dropping empty messages."""
    parts = []
    for current in _exception_chain(exc):
        message = str(current).strip()
        name = type(current).__name__
        parts.append(f"{name}: {message}" if message else name)
    return " <- ".join(parts)


def _exception_details(exc: BaseException) -> dict:
    """Expose classification fields only, without requests, headers or bodies."""
    chain = []
    for current in _exception_chain(exc):
        details = {"type": type(current).__name__, "module": type(current).__module__}
        status = getattr(current, "status_code", None)
        if not isinstance(status, int):
            status = getattr(getattr(current, "response", None), "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            details["status_code"] = status
        chain.append(details)
    return {**chain[0], "causes": chain[1:]}


class BaseJob(BaseComponent):
    """Shared Step resolution, validation and execution tracking."""

    component_type = ComponentEnum.JOB
    _track_execution_default = False

    def __init__(
        self,
        description: str = "",
        parameters: dict | None = None,
        result_kind: str = "auto",
        steps: list[ComponentConfig | dict] | None = None,
        enable_serve: bool = True,
        enabled: bool = True,
        track_execution: bool | None = None,
        **kwargs,
    ):
        JobConfig.check_options(kwargs)
        super().__init__(**kwargs)
        self.description = description
        self.result_kind = result_kind
        self.parameters = parameters or {}
        self._validator = None
        if self.parameters.get("additionalProperties") is False:
            from jsonschema import Draft202012Validator

            Draft202012Validator.check_schema(self.parameters)
            self._validator = Draft202012Validator(self.parameters)
        self.steps = [ComponentConfig.model_validate(step) for step in steps or ()]
        self.enabled = enabled
        self.enable_serve = enable_serve
        self.track_execution = self._track_execution_default if track_execution is None else track_execution
        self.step_specs: list[StepSpec] = []

    async def _start(self) -> None:
        if self.app_context is None:
            raise RuntimeError(f"app_context must be provided for job '{self.name}'")
        self.step_specs = [resolve_step(raw, self.app_context) for raw in self.steps]

    async def _close(self) -> None:
        self.step_specs.clear()

    def _build_steps(self) -> list["BaseStep"]:
        return [step_cls(**params) for step_cls, params in self.step_specs]

    def check_enabled(self) -> None:
        """Reject execution of a disabled job."""
        if not self.enabled:
            raise ValueError(f"Job '{self.name}' is disabled")

    @contextmanager
    def _execution(self, **kwargs) -> Iterator[RuntimeContext]:
        """Count one call and optionally track it, preserving the caller's error handling."""
        self.check_enabled()
        arguments = {**self.kwargs, **kwargs}
        if "_allowed_paths" in self.kwargs:
            arguments["_allowed_paths"] = PathRestrictions.combine(self.kwargs, kwargs)
        context = RuntimeContext(**arguments)
        owner = self.app_context
        execution = (
            owner.history.start_job_execution(self.name, track_execution=self.track_execution)
            if isinstance(owner, ApplicationContext)
            else None
        )
        context.job_execution = execution
        token = _current_job_execution.set(execution)
        try:
            yield context
        except BaseException as exc:
            if execution is not None:
                status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
                owner.history.finish_job_execution(self.name, execution, status, _describe_exception(exc))
            raise
        else:
            if execution is not None:
                status, error = self._outcome(context)
                owner.history.finish_job_execution(self.name, execution, status, error)
        finally:
            _current_job_execution.reset(token)

    @staticmethod
    def _outcome(context: RuntimeContext) -> tuple[JobExecutionStatus, str | None]:
        if not context.response.success:
            return "failed", context.stream_error or str(context.response.answer)
        if context.stream_error is not None:
            return "failed", context.stream_error
        if context.stop_event is not None and context.stop_event.is_set():
            return "stopped", None
        return "succeeded", None

    async def _run_steps(self, context: RuntimeContext) -> Response:
        """Execute fresh steps against a single invocation context."""
        if self._validator is not None:
            if error := next(self._validator.iter_errors(context.arguments), None):
                # Report the field, without echoing the caller's script or input data.
                raise ValueError(f"Invalid {self.name} arguments at {error.json_path} ({error.validator})")
        limits = context.data.pop("_session_step_grants", {}).get(self.name)
        for i, step in enumerate(self._build_steps()):
            if context.stop_event is not None and context.stop_event.is_set():
                break
            if limits is not None:
                step.tool_limits = limits[i]
            await step(context)
        return context.response

    @abstractmethod
    async def __call__(self, **kwargs):
        """Run a single invocation using the selected execution policy."""
