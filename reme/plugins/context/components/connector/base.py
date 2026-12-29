"""A configured connector collects one bounded batch into its own destination."""

from abc import ABC, abstractmethod

from pydantic import Field

from reme_app import Ref, Settings
from reme.core import BaseComponent
from reme.plugins.file_system import CallScope

from ...schema.message import FetchRequest, Page
from ..agent.plugin import PluginContextAgent


class BaseConnector(BaseComponent, ABC):
    component_type = "connector"
    requires_full_workspace = False

    @property
    def scope(self) -> CallScope:
        return self.store.scope

    @abstractmethod
    async def collect(self, scope: CallScope) -> dict:
        """Commit one batch and return its collection report."""


class MessageSettings(Settings):
    page_size: int = Field(default=20, gt=0, strict=True)


class BaseMessageConnector(BaseConnector):
    """The bound inbox commits a message page and its cursor atomically."""

    requires_full_workspace = True

    recipient = Ref(PluginContextAgent)

    settings_model = MessageSettings

    def _init(self):
        self.page_size = self.settings.page_size

    @property
    def store(self):
        return self.recipient.inbox

    @abstractmethod
    async def fetch(self, request: FetchRequest) -> Page | None:
        """Return None for no change, or an empty page to advance only the cursor."""

    async def collect(self, scope):
        scope.require(self.store.state_path, write=True)
        return {"created": await self.store.collect(self, page_size=self.page_size)}
