"""Contract for a rebuildable summary index."""

from abc import abstractmethod

from reme.enumeration import ComponentEnum

from ..base import RecordIndex


class BaseContextIndex(RecordIndex):
    component_type = ComponentEnum.CONTEXT_INDEX
    snapshot_kind = "context"

    @abstractmethod
    async def query(self, request, scope):
        """Return independently paginated, visible summary categories."""
