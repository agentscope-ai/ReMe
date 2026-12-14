"""Sequential Jobs turn uncaught Step errors into a response."""

from ..core.registry import R
from ..schema import Response
from .base import BaseJob


@R.register("base")
class SequentialJob(BaseJob):
    """Run each Step once and return the final response."""

    async def __call__(self, **kwargs) -> Response:
        """Run all steps in order, capturing any failure into the response."""
        async with self._execution(**kwargs) as context:
            return await self._respond(context)
