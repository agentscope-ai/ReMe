from ...core.access.policy import current_caller
from ...core.registry import register
from ...schema import FlowError, Request
from .. import BaseStep


class Help(Request):
    name: str | None = None


@register("help_step")
class HelpStep(BaseStep):
    input_model = Help

    async def execute(self, ctx):
        manager = ctx.app.job_manager
        caller = current_caller.get()
        if ctx.request.name:
            job = manager.get_visible(ctx.request.name, caller)
            if job is None:
                raise FlowError("not_found")
            return {"name": manager.full_name(job.name), "description": job.description, "parameters": job.schema()}
        return [{"name": n, "description": j.description} for n, j in manager.public(caller).items()]
