import os

from ...schema import Response, Settings
from ..base import BaseComponent


class ClientSettings(Settings):
    url: str
    token_env: str | None = None

    @property
    def token(self) -> str | None:
        # A remote service never inherits the host application's credential.
        return os.getenv(self.token_env) if self.token_env else None


class BaseClient(BaseComponent):
    settings_model = ClientSettings
    component_type = "client"

    async def call(self, job: str, /, **params) -> Response | dict | None:
        raise NotImplementedError

    async def list_actions(self) -> list[dict] | list[str]:
        raise NotImplementedError
