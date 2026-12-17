"""Validate and save a client-reported location fix."""

from pydantic import ValidationError

from ...components.location import BaseLocationHistory
from ...components.location.base import LocationAccessDenied, LocationConflict
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.location import LocationInput
from ..base_step import BaseStep


@R.register("location_append_step")
class LocationAppendStep(BaseStep):
    """Acknowledge one location fix after it is saved."""

    location = Ref(BaseLocationHistory, ComponentEnum.LOCATION, optional=True)

    async def execute(self):
        response = self.context.response
        history = self.location
        if history is None or not history.available:
            response.success = False
            response.answer = "Location history is unavailable."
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
                for key, value in self.context.arguments.items()
                if key not in {"metadata", "expected_workspace"}
            }
            fix = LocationInput.model_validate(fields)
            response.answer = await history.append(fix, allowed_paths=self.context.get("_allowed_paths"))
        except LocationAccessDenied as error:
            response.answer = str(error)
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
