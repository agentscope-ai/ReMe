"""Validate a restart and reserve the next supervised worker."""

from pydantic import ValidationError

from ...core.registry import R
from ...schema.launch import LaunchRejected, RestartRequest
from ..base_step import BaseStep


@R.register("restart_service_step")
class RestartServiceStep(BaseStep):
    config_keys = frozenset()

    @classmethod
    def get_default_parameters(cls):
        return RestartRequest.model_json_schema()

    async def execute(self):
        response = self.context.response
        try:
            restart = self.app_context.metadata.get("launch.restart")
            if restart is None:
                raise LaunchRejected(503, "Restart requires a supervised service")
            if self.context.get("_allowed_paths") is not None or self.context.get("_context_agent") is not None:
                raise LaunchRejected(403, "Restart requires full workspace access")
            request = RestartRequest.model_validate(self.context.arguments)
            response.answer = await restart(request, self.context.get("_defer_restart"))
        except ValidationError:
            response.success = False
            response.answer = "Invalid launch parameters"
            response.metadata["status_code"] = 422
        except LaunchRejected as error:
            response.success = False
            response.answer = str(error)
            response.metadata["status_code"] = error.status_code
        return response
