from ...core.access.policy import current_caller
from ...core.registry import register
from ...schema import ManageJobsRequest
from .. import BaseStep


@register("manage_jobs_step")
class ManageJobsStep(BaseStep):
    required_job = "manage_jobs"
    input_model = ManageJobsRequest

    async def execute(self, ctx):
        return await ctx.app.job_manager.manage(ctx.request, caller=current_caller.get())
