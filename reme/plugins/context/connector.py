"""A configured connector collects one bounded batch into its own destination."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from pydantic import Field

from reme.app import Ref, Settings
from reme.core.component import BaseComponent
from reme.enumeration import ComponentEnum
from reme.plugins.file_system import CallScope

from .inbox.message import MessageInbox


class BaseConnector(BaseComponent, ABC):
    component_type = ComponentEnum.CONNECTOR
    requires_full_workspace = False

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


class MessageSettings(Settings):
    page_size: int = Field(default=20, gt=0, strict=True)


class BaseMessageConnector(BaseConnector):
    """The bound inbox commits a message page and its cursor atomically."""

    requires_full_workspace = True

    store = Ref(MessageInbox)

    settings_model = MessageSettings

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.page_size = self.settings.page_size

    @abstractmethod
    async def fetch(self, request: FetchRequest) -> Page | None:
        """Return None for no change, or an empty page to advance only the cursor."""

    async def collect(self, scope):
        scope.require(self.store.state_path, write=True)
        return {"created": await self.store.collect(self, page_size=self.page_size)}
