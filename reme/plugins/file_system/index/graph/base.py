"""Read directed links from the published graph snapshot."""

from abc import abstractmethod

from reme.enumeration import ComponentEnum

from ..base import RecordIndex


class BaseFileGraph(RecordIndex):
    component_type = ComponentEnum.FILE_GRAPH
    snapshot_kind = "graph"

    @abstractmethod
    def resolve_name(self, local: str, readable) -> str | None:
        """Resolve a same-directory wiki candidate, returning None on ambiguity."""

    @abstractmethod
    async def get_nodes(self, paths=None, *, readable=None):
        """Return the requested file nodes."""

    @abstractmethod
    async def get_outlinks(self, path, scope="real", *, readable=None):
        """Return links originating at a node."""

    @abstractmethod
    async def get_inlinks(self, path, scope="real", *, readable=None):
        """Return original links pointing to a node, including their anchors."""
