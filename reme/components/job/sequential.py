"""Sequential Jobs turn uncaught Step errors into a response."""

from ...core.context import RuntimeContext
from ...core.registry import R
from ...schema import Response
from ...schema.response import JOB_ERROR_METADATA_KEY
from .base import BaseJob, _describe_exception, _exception_details


@R.register("base")
class SequentialJob(BaseJob):
    """Run each Step once and return the final response."""

    async def __call__(self, **kwargs) -> Response:
        """Run all steps in order, capturing any failure into the response."""
        merged = {**self.kwargs, **kwargs}
        context = RuntimeContext(**merged)
        with self._execution(context):
            try:
                await self._run_steps(context)
            except Exception as e:
                context.response.success = False
                context.response.answer = _describe_exception(e)
                self.logger.exception(f"Job '{self.name}' failed: {context.response.answer}")
                context.response.metadata[JOB_ERROR_METADATA_KEY] = _exception_details(e)
        return context.response
