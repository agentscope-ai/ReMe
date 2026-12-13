"""Abstract base class for keyword indexes (BM25 and other lexical backends)."""

from abc import abstractmethod
from collections.abc import Collection, Set

from ..base import BaseIndex
from ....enumeration import ComponentEnum


class BaseKeywordIndex(BaseIndex):
    """Common interface for keyword indexes (add / delete / retrieve / clear)."""

    component_type = ComponentEnum.KEYWORD_INDEX

    @property
    def document_ids(self) -> Set[str]:
        """Return live document IDs without materializing per-document metadata."""
        raise NotImplementedError(f"{type(self).__name__} does not expose live document IDs")

    def is_indexable(self, text: str) -> bool:
        """Return whether this backend can represent *text* as a document."""
        return bool(text)

    @abstractmethod
    async def add_docs(self, docs_dict: dict[str, str]) -> None:
        """Add or replace documents keyed by id."""

    @abstractmethod
    async def delete_docs(self, doc_ids: list[str]) -> None:
        """Delete documents by id; missing ids are skipped."""

    @abstractmethod
    async def retrieve(self, query: str, limit: int = 3) -> dict[str, float]:
        """Return top-`limit` doc_id → score for the given query."""

    @abstractmethod
    async def score_documents(self, query: str, document_ids: Collection[str]) -> dict[str, float]:
        """Score selected documents with corpus-wide statistics."""

    @abstractmethod
    async def retrieve_filtered(self, query: str, limit: int, document_ids: Collection[str]) -> dict[str, float]:
        """Restrict candidates before ranking the top results."""

    @abstractmethod
    async def search_passages(self, query, limit, *, scope, context_lines, matches=None, source_versions=None):
        """Return the number of examined candidates and live hits within the readable scope."""

    @abstractmethod
    async def clear(self) -> None:
        """Wipe in-memory state and remove any persisted artifacts."""

    async def reset_index(self, docs_dict: dict[str, str]) -> None:
        """Wipe the index, rebuild it from `docs_dict`, and persist the result."""
        await self.clear()
        await self.add_docs(docs_dict)
        await self.dump()

    async def optimize_index(self) -> None:
        """Compact or rebuild the index. No-op by default; override as needed."""
