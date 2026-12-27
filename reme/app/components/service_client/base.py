import os

from ...schema import Response, Settings
from ..base import BaseComponent


class ServiceClientSettings(Settings):
    url: str
    token_env: str | None = None

    @property
    def token(self) -> str | None:
        # A remote service never inherits the host application's credential.
        return os.getenv(self.token_env) if self.token_env else None


class BaseServiceClient(BaseComponent):
    settings_model = ServiceClientSettings
    component_type = "service_client"

    async def call(self, job: str, /, **params) -> Response | dict | None:
        raise NotImplementedError

    async def list_actions(self) -> list[dict] | list[str]:
        raise NotImplementedError
