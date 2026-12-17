"""Base step class for LLM workflow execution."""

from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, Any

from ..core.component import ComponentMixin
from ..core.context import RuntimeContext
from ..core.registry import resolve_step
from ..enumeration import ComponentEnum
from ..schema import ApplicationConfig, Response
from ..utils.prompt import PromptHandler

if TYPE_CHECKING:
    from ..jobs import BaseJob
    from ..core.context import ApplicationContext

_DispatchStep = str | dict[str, Any]


class BaseStep(ComponentMixin, ABC):
    """Composable unit of an LLM workflow."""

    component_type = ComponentEnum.STEP

    def __init__(
        self,
        name: str | None = None,
        backend: str = "",
        app_context: "ApplicationContext | None" = None,
        language: str = "",
        prompt_dict: dict[str, str] | None = None,
        input_mapping: dict[str, str] | None = None,
        output_mapping: dict[str, str] | None = None,
        **kwargs,
    ):
        super().__init__(name=name, backend=backend, app_context=app_context, **kwargs)
        self.language = language or (self.app_context.app_config.language if self.app_context is not None else "")
        self.input_mapping = input_mapping
        self.output_mapping = output_mapping
        self.context: RuntimeContext | None = None

        self._prompt_dict = prompt_dict

    @cached_property
    def prompt(self) -> PromptHandler:
        """Only Steps using prompts need to look up templates."""
        return PromptHandler.for_class(type(self), self.language).load_prompt_dict(self._prompt_dict)

    @abstractmethod
    async def execute(self):
        """Run the step's logic against ``self.context``."""

    async def __call__(self, context: RuntimeContext | None = None, **kwargs):
        # Clear cached Ref values so context-supplied overrides take effect.
        for key in [k for k in self.__dict__ if k.startswith("_ref_")]:
            del self.__dict__[key]
        self.context = RuntimeContext.from_context(context, **kwargs)
        assert self.context is not None
        execution = self.context.job_execution
        previous = None
        failed = False
        response_failed = None
        if execution is not None and self.app_context is not None:
            previous = self.app_context.history.enter_job_step(execution, self.backend or self.name)
            self.context.step_error = None
        try:
            if self.input_mapping:
                self.context.apply_mapping(self.input_mapping)
            result = await self.execute()
            if self.output_mapping:
                self.context.apply_mapping(self.output_mapping)
            response_failed = not self.context.response.success or self.context.stream_error is not None
            return result
        except Exception as exc:
            # Preserve the innermost path while an error is propagated or wrapped.
            # A later independent failure replaces an error handled inside a parent.
            if previous is not None:
                previous_error = self.context.step_error
                cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
                failed = previous_error is None or (previous_error is not exc and previous_error is not cause)
                self.context.step_error = exc
            raise
        finally:
            if previous is not None:
                self.app_context.history.leave_job_step(
                    execution,
                    previous,
                    failed,
                    response_failed,
                )
                if not previous[0]:
                    self.context.step_error = None

    def prompt_format(self, prompt_name: str, **kwargs) -> str:
        """Format a named prompt template with the given kwargs."""
        return self.prompt.prompt_format(prompt_name=prompt_name, **kwargs)

    def get_prompt(self, prompt_name: str) -> str:
        """Return a named prompt template as-is."""
        return self.prompt.get_prompt(prompt_name=prompt_name)

    def config_value(self, key: str):
        """Return an app config value, falling back to ApplicationConfig defaults."""
        if self.app_context is not None:
            value = getattr(self.app_context.app_config, key)
            if value not in (None, ""):
                return value
        return getattr(ApplicationConfig(), key)

    def get_job(self, name: str, /) -> "BaseJob | None":
        """Return a job by name."""
        if self.app_context is None:
            raise RuntimeError("Cannot get job without an app context")
        return self.app_context.jobs.get(name)

    async def run_job(self, name: str, /, **kwargs) -> Response:
        """Execute a job by name and kwargs, return the final response."""
        job: "BaseJob | None" = self.get_job(name)
        if job is None:
            raise RuntimeError(f"Job {name} not found")
        return await job(**kwargs)

    async def dispatch_steps(self, dispatch_steps: list[_DispatchStep], **kwargs) -> list[Response]:
        """Run dispatch steps against the current context.

        Callers pass producer-specific values, usually ``changes=...``. Existing
        context data is preserved for downstream handlers.
        """
        if self.context is None:
            raise RuntimeError("Cannot dispatch steps without a runtime context")

        responses: list[Response] = []
        for raw in dispatch_steps:
            step_cls, params = resolve_step(raw, self.app_context)
            responses.append(await step_cls(**params)(self.context, **kwargs))
        return responses
