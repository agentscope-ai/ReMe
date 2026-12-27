"""Abstract base class for keyword indexes (BM25 and other lexical backends)."""

from abc import abstractmethod

from reme.enumeration import ComponentEnum

from ..base import BaseIndex


class BaseKeywordIndex(BaseIndex):
    """Rank indexed workspace files and read passages from verified sources."""

    component_type = ComponentEnum.KEYWORD_INDEX

    @abstractmethod
    async def search_passages(self, query, limit, *, scope, context_lines, matches=None, source_hashes=None):
        """Return the number of examined candidates and live hits within the readable scope."""

    @abstractmethod
    async def clear(self) -> None:
        """Wipe in-memory state and remove any persisted artifacts."""
