"""Read workspace location observations without prompting a device."""

from pydantic import ValidationError

from ..base_step import BaseStep, Ref
from ..file_io._path import check_path_permission
from ...components.location import BaseLocationHistory
from ...components.location.base import LOCATION_DIR, InvalidLocationSnapshot
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.location import LocationQuery


@R.register("location_list_step")
class LocationListStep(BaseStep):
    """Return a page of recent committed fixes."""

    history = Ref(BaseLocationHistory, ComponentEnum.LOCATION, optional=True)

    async def execute(self):
        response = self.context.response
        history = self.history
        if history is None or not history.available:
            response.success = False
            response.answer = "Location history is unavailable."
            return response
        if not check_path_permission(
            self.workspace_path,
            self.workspace_path / LOCATION_DIR,
            self.context.get("_allowed_paths"),
        ):
            response.success = False
            response.answer = "Location history is outside the allowed workspace paths."
            return response
        try:
            response.answer = await history.list(
                LocationQuery.model_validate(
                    {key: self.context.get(key) for key in LocationQuery.model_fields if key in self.context.data},
                ),
            )
        except InvalidLocationSnapshot as error:
            response.success = False
            response.answer = str(error)
            response.metadata["code"] = "snapshot_invalid"
        except ValidationError:
            response.success = False
            response.answer = "Invalid location pagination or device filter."
        return response
