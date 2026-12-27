from ...core.registry import register
from .. import BaseStep


@register("health_check_step")
class HealthCheckStep(BaseStep):
    async def execute(self, ctx):
        app = ctx.app
        return {
            "alive": True,
            "ready": app.started and not app.schedules.drained,
            "worker_id": app.worker_id,
        }
