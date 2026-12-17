"""Bind the sender from the active task or the recipient from the service Job."""

from ...components.context_agent.control import current_run
from ...components.inbox import ReMeInbox
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


@R.register("manage_reminder_step")
class ManageReminderStep(BaseStep):
    inbox = Ref(ReMeInbox, ComponentEnum.INBOX)

    async def execute(self):
        run = current_run(self)
        if run:
            inbox = run.agent.personal
            if not isinstance(inbox, ReMeInbox) or "manage_reminder" not in run.agent.job_tools:
                raise PermissionError("No authorized reminder recipient")
            source = run.agent.name
        elif self.kwargs.get("inbox") and self.context.get("_allowed_paths") is None:
            inbox, source = self.inbox, None
        else:
            raise PermissionError("No recipient bound")
        self.context.response.answer = await inbox.manage(source=source, **self.context.arguments)
        return self.context.response
