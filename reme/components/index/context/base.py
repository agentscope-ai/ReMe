"""Contract for a rebuildable overview and session activity index."""

from abc import abstractmethod

from ....enumeration import ComponentEnum
from ..base import RecordIndex


class BaseContextIndex(RecordIndex):
    component_type = ComponentEnum.CONTEXT_INDEX
    snapshot_kind = "context"

    @abstractmethod
    async def query(self, request, scope):
        """Return independently paginated, visible overview categories."""
