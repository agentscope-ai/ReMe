"""A configured connector collects one bounded batch into its own destination."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ...core.component import BaseComponent
from ...enumeration import ComponentEnum
from ..file_system import CallScope


class BaseConnector(BaseComponent, ABC):
    component_type = ComponentEnum.CONNECTOR
    rebuild_on_dependency_change = True
    requires_full_workspace = False

    def __init__(self, *, store, store_type, **kwargs):
        super().__init__(**kwargs)
        if not store:
            raise ValueError("A collection destination is required")
        self.store = self.bind(store, store_type, optional=False)
        self._store_type = store_type

    async def _start(self):
        if not isinstance(self.store, self._store_type):
            raise ValueError(f"{self.name} requires a {self._store_type.__name__}")

    @property
    def scope(self) -> CallScope:
        return self.store.scope

    @abstractmethod
    async def collect(self, scope: CallScope) -> dict:
        """Commit one batch and return its collection report."""


@dataclass(frozen=True)
class FetchRequest:
    cursor: dict | None
    limit: int


@dataclass(frozen=True)
class Page:
    items: list[dict]
    next_cursor: dict


class BaseMessageConnector(BaseConnector):
    """The bound inbox commits a message page and its cursor atomically."""

    requires_full_workspace = True

    def __init__(self, *, inbox, page_size=20, **kwargs):
        from ..inbox import MessageInbox

        super().__init__(store=inbox, store_type=MessageInbox, **kwargs)
        if type(page_size) is not int or page_size < 1:
            raise ValueError("Expected a positive page_size")
        self.page_size = page_size

    @abstractmethod
    async def fetch(self, request: FetchRequest) -> Page | None:
        """Return None for no change, or an empty page to advance only the cursor."""

    async def collect(self, scope):
        scope.require(self.store.state_path, write=True)
        return {"created": await self.store.collect(self, page_size=self.page_size)}
