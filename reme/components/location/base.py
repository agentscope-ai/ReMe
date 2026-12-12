"""Backend contract for workspace location history."""

from abc import abstractmethod

from ...core.component import BaseComponent
from ...enumeration import ComponentEnum
from ...schema.location import LocationInput, LocationQuery

LOCATION_DIR = "location"


class LocationAccessDenied(PermissionError):
    """The request cannot access this location history."""


class LocationConflict(ValueError):
    """A location ID was reused for a different fix."""


class InvalidLocationSnapshot(ValueError):
    """The snapshot no longer applies to this query."""


class BaseLocationHistory(BaseComponent):
    """Append device fixes and read saved observations within a workspace."""

    component_type = ComponentEnum.LOCATION

    @property
    @abstractmethod
    def available(self) -> bool:
        """Whether the history can be used."""

    @abstractmethod
    async def append(self, fix: LocationInput, *, allowed_paths=None) -> dict:
        """Persist one fix and return its receipt, including on an identical retry."""

    @abstractmethod
    async def list(self, query: LocationQuery, *, allowed_paths=None) -> dict:
        """Return a page of observations and its snapshot."""
