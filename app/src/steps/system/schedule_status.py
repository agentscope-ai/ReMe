"""Read timer state without exposing scheduler controls, params or task results."""

from ...core import register
from ..base import BaseStep


@register("schedule_status_step")
class ScheduleStatusStep(BaseStep):
    async def execute(self, ctx):
        return [timer.describe() for timer in ctx.app.schedules.timers.values()]
