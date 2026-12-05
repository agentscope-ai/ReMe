"""Validate and save a client-reported location fix."""

from pydantic import ValidationError

from ..base_step import BaseStep, Ref
from ..file_io._path import check_path_permission
from ...components.location import BaseLocationHistory
from ...components.location.base import LOCATION_DIR, LocationConflict
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.location import LocationInput


@R.register("location_append_step")
class LocationAppendStep(BaseStep):
    """Acknowledge one location fix after it is saved."""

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
        expected = self.context.get("expected_workspace")
        if expected is not None and expected != str(self.workspace_path):
            response.success = False
            response.answer = "ReMe workspace changed."
            response.metadata["code"] = "workspace_changed"
            return response

        try:
            fields = {
                key: value
                for key, value in self.context.data.items()
                if key not in {"metadata", "_allowed_paths", "expected_workspace"}
            }
            fix = LocationInput.model_validate(fields)
            response.answer = await history.append(fix)
        except ValidationError:
            response.answer = "Invalid location record."
            response.metadata["code"] = "location_invalid"
        except LocationConflict as error:
            response.answer = str(error)
            response.metadata["code"] = "location_conflict"
        except (OSError, RuntimeError):
            response.answer = "Could not save the location record."
        else:
            return response

        response.success = False
        return response
