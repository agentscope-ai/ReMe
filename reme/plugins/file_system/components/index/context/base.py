"""Contract for a rebuildable summary index."""

from abc import abstractmethod

from ..base import RecordIndex


class BaseContextIndex(RecordIndex):
    component_type = "context_index"
    snapshot_kind = "context"

    @abstractmethod
    async def query(self, request, scope):
        """Return independently paginated, visible summary categories."""
