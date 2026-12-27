import os

from ...core.registry import register
from ...schema import FlowError, Response
from .base import BaseClient


@register("http")
class HttpClient(BaseClient):
    async def _start(self):
        import httpx

        token = os.environ.get(self.settings.token_env)
        self.client = httpx.AsyncClient(
            base_url=self.settings.url,
            headers={"Authorization": "Bearer " + token} if token else {},
            timeout=60,
        )

    async def _close(self):
        if hasattr(self, "client"):
            await self.client.aclose()

    async def call(self, job: str, **params) -> Response:
        return Response.model_validate((await self.client.post("/jobs/" + job, json=params)).json())

    async def list_actions(self) -> list[dict]:
        result = await self.call("help")
        if not result.success:
            raise FlowError(**result.metadata["error"])
        return result.answer
