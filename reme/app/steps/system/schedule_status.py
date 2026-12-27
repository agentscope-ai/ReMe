"""Read timer state without exposing scheduler controls, params or task results."""

from ...core.registry import register
from .. import BaseStep


@register("schedule_status_step")
class ScheduleStatusStep(BaseStep):
    async def execute(self, ctx):
        return [timer.describe() for timer in ctx.app.schedules.timers.values()]
