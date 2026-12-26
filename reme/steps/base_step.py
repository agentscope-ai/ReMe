"""Base step class for LLM workflow execution."""

from abc import ABC, abstractmethod
from functools import cached_property, lru_cache

from ..core.component import ComponentMixin
from ..core.context import RuntimeContext
from ..enumeration import ComponentEnum
from ..utils.prompt import PromptHandler


@lru_cache(maxsize=128)
def _step_prompts(cls):
    # Steps are short-lived. Share only templates, never rendered batch data.
    return PromptHandler.for_class(cls, "").data


class BaseStep(ComponentMixin, ABC):
    """Composable unit of an LLM workflow."""

    component_type = ComponentEnum.STEP
    # Extensions may declare a closed set of options. Ref names are accepted automatically.
    config_keys: frozenset[str] | None = None

    @classmethod
    def prepare_options(cls, context, options):
        return options

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.context: RuntimeContext | None = None

    @cached_property
    def prompt(self) -> PromptHandler:
        language = self.app_context.app_config.language if self.app_context else ""
        return PromptHandler(language).load_prompt_dict(_step_prompts(type(self)))

    def get_description(self, scope=None) -> str:
        """Render before execution, when no request context exists."""
        return ""

    @classmethod
    def get_default_parameters(cls) -> dict:
        """Supply the request schema for a Job containing this single Step."""
        return {}

    @staticmethod
    def get_parameters(parameters, scope):
        """Narrow the model-facing schema for the caller without changing Job validation."""
        return parameters

    @abstractmethod
    async def execute(self):
        """Run the step's logic against ``self.context``."""

    async def __call__(self, context: RuntimeContext | None = None, **kwargs):
        # Clear cached Ref values so replacements take effect.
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
            result = await self.execute()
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
