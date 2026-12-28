from ...core.registry import register
from ...schema import FlowError
from .base import BaseDaemonClient


@register("local")
class LocalDaemonClient(BaseDaemonClient):
    """The worker supplies its private endpoint at startup."""

    def __init__(self, endpoint=None, **kwargs):
        super().__init__(**kwargs)
        self.endpoint = endpoint

    async def _start(self):
        if not self.endpoint:
            raise FlowError("daemon_unavailable")

    async def _send(self, op, **data):
        from ...daemon.channel import send

        return await send(self.endpoint, op, **data)
