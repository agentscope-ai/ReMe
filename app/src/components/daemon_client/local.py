from pydantic import Field

from ...schema import Settings
from .base import BaseDaemonClient


class LocalDaemonSettings(Settings):
    port: int = Field(ge=1, le=65535)
    token: str = Field(min_length=1, repr=False)


class LocalDaemonClient(BaseDaemonClient):
    """The worker supplies its private endpoint at startup."""

    settings_model = LocalDaemonSettings

    async def _send(self, op, **data):
        from ...daemon.channel import send

        return await send(self.settings.model_dump(), op, **data)
