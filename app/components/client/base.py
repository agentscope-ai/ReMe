from ...schema import Response, Settings
from ..base import BaseComponent


class ClientSettings(Settings):
    url: str
    token_env: str = "FLOWLLM_TOKEN"


class BaseClient(BaseComponent):
    settings_model = ClientSettings
    component_type = "client"

    async def call(self, job: str, **params) -> Response | dict | None:
        raise NotImplementedError

    async def list_actions(self) -> list[dict] | list[str]:
        raise NotImplementedError
