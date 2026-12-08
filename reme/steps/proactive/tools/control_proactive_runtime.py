"""Accept interval decisions from the current automatic task round."""

from ..base import BaseAgentStep
from ....core.registry import R
from ....schema.proactive_agent import ControlProactiveRuntimeRequest


@R.register("control_proactive_runtime_step")
class ControlProactiveRuntimeStep(BaseAgentStep):
    """Stage a decision for the round's durable commit."""

    async def execute(self):
        request = ControlProactiveRuntimeRequest.model_validate(self.parameters())
        runtime = await self.agent_manager.resolve(self.context.get("_agent_name"))
        self.require_paths(runtime.directory)
        definition = await runtime.definition()
        run = runtime.active_run
        if (
            definition.agent_type != "interval"
            or definition.interval_minutes is None
            or run is None
            or run["phase"] != "working"
            or self.context.get("_run_id") != run["run_id"]
        ):
            raise ValueError("Interval control requires the active recurring round")
        decision = request.model_dump()
        if run.setdefault("interval_control", decision) != decision:
            raise ValueError("This round already proposed a different interval decision")
        self.context.response.answer = {"accepted": True}
        return self.context.response
