"""Read directed links from the published graph snapshot."""

from abc import abstractmethod

from ..base import RecordIndex
from ....enumeration import ComponentEnum


class BaseFileGraph(RecordIndex):
    component_type = ComponentEnum.FILE_GRAPH
    snapshot_kind = "graph"

    @abstractmethod
    async def get_nodes(self, paths=None):
        """Return the requested file nodes."""

    @abstractmethod
    async def get_outlinks(self, path, scope="real"):
        """Return links originating at a node."""

    @abstractmethod
    async def get_inlinks(self, path, scope="real"):
        """Return original links pointing to a node, including their anchors."""
