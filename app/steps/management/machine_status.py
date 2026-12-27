from ...components.machine import MachineComponent
from ...core.registry import register
from ...schema import MachineStatusRequest
from .. import BaseStep, Ref


@register("machine_status_step")
class MachineStatusStep(BaseStep):
    required_job = "machine_status"
    input_model = MachineStatusRequest
    machine = Ref(MachineComponent)

    async def execute(self, ctx):
        sections = ctx.request.sections
        return await self.machine.status(sections)
