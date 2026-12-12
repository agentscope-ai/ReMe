"""Shared Job validation, Step resolution and invocation tracking."""

import asyncio
from abc import abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ...core.component import BaseComponent
from ...core.context import ApplicationContext, RuntimeContext, _current_job_execution
from ...core.registry import resolve_step
from ...enumeration import ComponentEnum
from ...schema import ComponentConfig, Response

if TYPE_CHECKING:
    from ...steps import BaseStep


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
        init_steps: list[ComponentConfig | dict] | None = None,
        **kwargs,
    ):
        if init_steps:
            raise ValueError("init_steps is only supported by cron jobs")
        super().__init__(**kwargs)
        self.description = description
        self.result_kind = result_kind
        self.parameters = parameters or {}
        self._validator = None
        if self.parameters.get("additionalProperties") is False:
            from jsonschema import Draft202012Validator

            Draft202012Validator.check_schema(self.parameters)
            self._validator = Draft202012Validator(self.parameters)
        self.step_configs = steps or []
        self.enabled = enabled
        self.enable_serve = enable_serve
        self.track_execution = self._track_execution_default if track_execution is None else track_execution
        self.step_specs: list[tuple[type["BaseStep"], dict]] = []

    async def _start(self) -> None:
        if self.app_context is None:
            raise RuntimeError(f"app_context must be provided for job '{self.name}'")
        self.step_specs = [self._resolve_step(raw) for raw in self.step_configs]

    async def _close(self) -> None:
        self.step_specs.clear()

    def _resolve_step(self, raw: ComponentConfig | dict) -> tuple[type["BaseStep"], dict]:
        """Validate a step config and look up its class via the registry."""
        return resolve_step(raw, self.app_context)

    def _build_steps(self) -> list["BaseStep"]:
        # dict(params) copies kwargs so steps cannot mutate the shared spec.
        return [step_cls(**dict(params)) for step_cls, params in self.step_specs]

    def check_enabled(self) -> None:
        """Reject execution of a disabled job."""
        if not self.enabled:
            raise ValueError(f"Job '{self.name}' is disabled")

    @contextmanager
    def _execution(self, context: RuntimeContext):
        """Count one call and optionally track it, preserving the caller's error handling."""
        self.check_enabled()
        owner = self.app_context
        execution = (
            owner.start_job_execution(self.name, track_execution=self.track_execution)
            if isinstance(owner, ApplicationContext)
            else None
        )
        context.job_execution = execution
        token = _current_job_execution.set(execution)
        try:
            yield
        except BaseException as exc:
            if execution is not None:
                status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
                owner.finish_job_execution(self.name, execution, status, _describe_exception(exc))
            raise
        else:
            if execution is not None:
                if not context.response.success:
                    status, error = "failed", context.stream_error or str(context.response.answer)
                elif context.stream_error is not None:
                    status, error = "failed", context.stream_error
                elif context.stop_event is not None and context.stop_event.is_set():
                    status, error = "stopped", None
                else:
                    status, error = "succeeded", None
                owner.finish_job_execution(self.name, execution, status, error)
        finally:
            _current_job_execution.reset(token)

    async def _run_steps(self, context: RuntimeContext) -> Response:
        """Execute fresh steps against a single invocation context."""
        if self._validator is not None:
            if error := next(self._validator.iter_errors(context.arguments), None):
                # Report the field, without echoing the caller's script or input data.
                raise ValueError(f"Invalid {self.name} arguments at {error.json_path} ({error.validator})")
        limits = context.data.pop("_session_step_grants", {}).get(self.name)
        for i, step in enumerate(self._build_steps()):
            if limits is not None:
                step.tool_limits = limits[i]
            await step(context)
        return context.response

    @abstractmethod
    async def __call__(self, **kwargs):
        """Run a single invocation using the selected execution policy."""
