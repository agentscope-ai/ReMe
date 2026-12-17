"""A source reads one bounded batch. Its caller persists the result and cursor together."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ...core.component import BaseComponent
from ...enumeration import ComponentEnum


@dataclass(frozen=True)
class FetchRequest:
    cursor: dict | None
    limit: int


@dataclass(frozen=True)
class Page:
    items: list[dict]
    next_cursor: dict


class BaseConnector(BaseComponent, ABC):
    component_type = ComponentEnum.CONNECTOR

    @abstractmethod
    async def fetch(self, request: FetchRequest) -> Page | None:
        """Return None for no change, or an empty page to advance only the cursor."""
