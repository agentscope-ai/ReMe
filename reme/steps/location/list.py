"""Read workspace location observations without prompting a device."""

from pydantic import ValidationError

from ...components.location import BaseLocationHistory
from ...components.location.base import InvalidLocationSnapshot, LocationAccessDenied
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.location import LocationQuery
from ..base_step import BaseStep


@R.register("location_list_step")
class LocationListStep(BaseStep):
    """Return a page of recent committed fixes."""

    location = Ref(BaseLocationHistory, ComponentEnum.LOCATION, optional=True)

    async def execute(self):
        response = self.context.response
        history = self.location
        if history is None or not history.available:
            response.success = False
            response.answer = "Location history is unavailable."
            return response
        try:
            response.answer = await history.list(
                LocationQuery.model_validate(
                    {key: self.context.get(key) for key in LocationQuery.model_fields if key in self.context.data},
                ),
                allowed_paths=self.context.get("_allowed_paths"),
            )
        except LocationAccessDenied as error:
            response.success = False
            response.answer = str(error)
        except InvalidLocationSnapshot as error:
            response.success = False
            response.answer = str(error)
            response.metadata["code"] = "snapshot_invalid"
        except ValidationError:
            response.success = False
            response.answer = "Invalid location pagination or device filter."
        return response
