"""Report component readiness without traversing objects or opening SDK clients."""

from ..base_step import BaseStep
from ..._version import __version__
from ...core.registry import R


@R.register("health_check_step")
class HealthCheckStep(BaseStep):
    async def execute(self):
        components = {}
        healthy = True
        for kind, group in self.app_context.components.items():
            bucket = components[kind] = {}
            for name, instance in group.items():
                state = {"is_started": instance.is_started}
                if hasattr(instance, "source_snapshot_valid"):
                    state["index_ready"] = instance.source_snapshot_valid
                if kind == "location":
                    state["available"] = instance.available
                healthy &= state["is_started"] and state.get("available", True)
                bucket[name] = state
        health = {"version": __version__, "healthy": healthy, "components": components}
        if run_id := self.app_context.metadata.get("launch.run_id"):
            health["run_id"] = run_id
        self.context.response.metadata["health"] = health
        self.context.response.answer = "healthy" if healthy else "unhealthy"
        return self.context.response
