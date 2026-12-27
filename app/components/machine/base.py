from ..base import BaseComponent


class MachineComponent(BaseComponent):
    component_type = "machine"

    async def status(self, sections=None):
        raise NotImplementedError
