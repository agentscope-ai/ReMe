from ..core.access.policy import current_caller
from ..schema import FlowError


class TaskClient:
    def __init__(self, ctx):
        self.ctx = ctx

    async def submit(self, name, *, args):
        ctx = self.ctx
        if not ctx.app.daemon:
            raise FlowError("daemon_unavailable")
        return await ctx.app.daemon.submit(name, args, caller=current_caller.get())

    async def active(self):
        if not self.ctx.app.daemon:
            raise FlowError("daemon_unavailable")
        return await self.ctx.app.daemon.internal("active")
