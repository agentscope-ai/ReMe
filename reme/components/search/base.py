"""Public contract for a web search provider."""

from abc import abstractmethod
from dataclasses import dataclass

from ...core.component import BaseComponent
from ...enumeration import ComponentEnum


@dataclass(frozen=True)
class SearchResult:
    search_info: dict
    content: str
    model: str
    request_id: str
    usage: dict


class SearchUnavailable(RuntimeError):
    """The configured provider is unavailable for this request."""


class BaseSearch(BaseComponent):
    component_type = ComponentEnum.SEARCH

    @abstractmethod
    async def search(self, query: str) -> SearchResult:
        """Return ordered sources, generated text and usage."""
