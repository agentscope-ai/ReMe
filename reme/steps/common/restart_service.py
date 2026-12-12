"""Reserve a restart of the supervised worker."""

from ...core.registry import R
from ...daemon.launch_management import LaunchRejected
from ..base_step import BaseStep


@R.register("restart_service_step")
class RestartServiceStep(BaseStep):

    async def execute(self):
        response = self.context.response
        try:
            receipt = await self.context["_reserve"](self.context["args"], self.context.get("if_match"))
        except LaunchRejected as error:
            response.success = False
            response.answer = str(error)
            response.metadata["status_code"] = error.status_code
        else:
            response.answer = receipt
        return response
