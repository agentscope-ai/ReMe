"""Shared Job validation, Step resolution and invocation tracking."""

import asyncio
from abc import abstractmethod
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext

from ..core.component import BaseComponent
from ..core.context import ApplicationContext, RuntimeContext, _current_job_execution
from ..core.registry import R
from ..config.loader import deep_merge_config
from ..config.prepare import copy_options, prepare_step
from ..enumeration import ComponentEnum
from ..schema import ComponentConfig, JobExecutionStatus, Response
from ..schema.file_path import PathRestrictions
from ..schema.response import JOB_ERROR_METADATA_KEY
from ..utils.prompt import localized_schema, pop_description_translation, primary_language


def _public_parameters(schema, defaults, validator):
    """Describe inputs before defaults are filled. Validate the merged call against the original schema."""
    properties = schema.get("properties", {})
    if not defaults:
        return schema
    if validator:
        for key, value in defaults.items():
            if key not in properties or not validator.evolve(schema=properties[key]).is_valid(value):
                raise ValueError(f"Invalid Job default for {key!r}")

    def project(branch):
        # Conditional clauses also see the merged object, including omitted fields.
        if not isinstance(branch, dict):
            return
        required = [key for key in branch.get("required", ()) if key not in defaults]
        if validator:
            for key, rule in branch.get("properties", {}).items():
                if key in defaults and not validator.evolve(schema=rule).is_valid(defaults[key]):
                    required.append(key)
        if required or "required" in branch:
            branch["required"] = required
        for keyword in ("allOf", "anyOf", "oneOf"):
            for child in branch.get(keyword, ()):
                project(child)
        for keyword in ("if", "then", "else", "not"):
            project(branch.get(keyword))

    public = copy_options(schema)
    project(public)
    for key in properties.keys() & defaults.keys():
        field = public["properties"][key]
        if isinstance(field, dict):
            field["default"] = copy_options(defaults[key])
    return public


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
        defaults: dict | None = None,
        allowed_paths: list[str] | None = None,
        result_kind: str = "auto",
        steps: list[ComponentConfig] | None = None,
        lock_group: str | None = None,
        exposure: str = "tool",
        enabled: bool = True,
        track_execution: bool | None = None,
        *,
        name=None,
        backend="",
        app_context=None,
        **kwargs,
    ):
        super().__init__(name=name, backend=backend, app_context=app_context)
        self.kwargs = kwargs
        self.language = primary_language(self.app_context.app_config.language) if self.app_context else ""
        self._description = pop_description_translation(self.kwargs, self.language) or description
        self.defaults = defaults or {}
        self.allowed_paths = allowed_paths
        self.result_kind = result_kind
        self.steps = self._prepare(steps)
        self.single_step = self.steps[0] if len(self.steps) == 1 else None
        schema = self.single_step.implementation.get_default_parameters() if self.single_step else {}
        schema = localized_schema(deep_merge_config(schema, parameters or {}), self.language)
        self._validator = None
        if schema.get("additionalProperties") is False:
            from jsonschema import Draft202012Validator

            Draft202012Validator.check_schema(schema)
            self._validator = Draft202012Validator(schema)
        self.parameters = _public_parameters(schema, self.defaults, self._validator)
        if lock_group is not None and (not isinstance(lock_group, str) or not lock_group.strip()):
            raise ValueError("lock_group must be a nonempty group name")
        self.lock_group = lock_group
        self.enabled = enabled
        self.exposure = exposure
        self.track_execution = self._track_execution_default if track_execution is None else track_execution

    def _prepare(self, steps):
        return tuple(prepare_step(raw, self.app_context) for raw in steps or ())

    @property
    def description(self) -> str:
        """A configured summary describes the whole workflow. Only a single Step can supply a default."""
        if self._description or not self.single_step:
            return self._description
        return self.single_step.build(self.app_context).get_description()

    @property
    def all_steps(self):
        return self.steps

    def check_enabled(self) -> None:
        """Reject execution of a disabled job."""
        if not self.enabled:
            raise ValueError(f"Job '{self.name}' is disabled")

    @asynccontextmanager
    async def _execution(self, **kwargs) -> AsyncIterator[RuntimeContext]:
        """Count one call and optionally track it, preserving the caller's error handling."""
        self.check_enabled()
        guard = self.app_context.job_guard(self.lock_group) if self.lock_group else nullcontext()
        async with guard:
            with self._track(**kwargs) as context:
                yield context

    @contextmanager
    def _track(self, **kwargs) -> Iterator[RuntimeContext]:
        defaults = copy_options(self.defaults)
        if self.allowed_paths is not None:
            kwargs["_allowed_paths"] = PathRestrictions.combine(self.allowed_paths, kwargs.get("_allowed_paths"))
        defaults.update(kwargs)
        context = RuntimeContext(**defaults)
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

    async def _run_steps(self, context: RuntimeContext, selection=None) -> Response:
        """Execute fresh steps against a single invocation context."""
        if self._validator is not None:
            if error := next(self._validator.iter_errors(context.arguments), None):
                # Report the field, without echoing the caller's script or input data.
                raise ValueError(f"Invalid {self.name} arguments at {error.json_path} ({error.validator})")
        for spec in self.steps if selection is None else selection:
            if context.stop_event is not None and context.stop_event.is_set():
                break
            await spec.build(self.app_context)(context)
        return context.response

    async def _respond(self, context: RuntimeContext, selection=None) -> Response:
        """Convert an uncaught Step failure into a single foreground response."""
        try:
            return await self._run_steps(context, selection)
        except Exception as exc:
            context.response.success = False
            context.response.answer = _describe_exception(exc)
            context.response.metadata[JOB_ERROR_METADATA_KEY] = _exception_details(exc)
            self.logger.exception(f"Job '{self.name}' failed: {context.response.answer}")
            return context.response

    @abstractmethod
    async def __call__(self, **kwargs):
        """Run a single invocation using the selected execution policy."""


@R.register("base")
class SequentialJob(BaseJob):
    """Run each Step once and return the final response."""

    async def __call__(self, **kwargs) -> Response:
        """Run all steps in order, capturing any failure into the response."""
        async with self._execution(**kwargs) as context:
            return await self._respond(context)
