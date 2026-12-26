"""Bind the sender from the active task or the recipient from the service Job."""

from copy import deepcopy

from ...components.context_agent import ContextRun
from ...components.inbox import ReMeInbox
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


@R.register("manage_reminder_step")
class ManageReminderStep(BaseStep):
    config_keys = frozenset()
    inbox = Ref(ReMeInbox, ComponentEnum.INBOX)

    def get_description(self, scope=None):
        return self.prompt.prompt_format(
            "manage_reminder_description", recipient=scope is None, sender=scope is not None
        ).strip()

    @staticmethod
    def get_parameters(parameters, scope):
        # The Job validates both roles. Each tool advertises only the actions it can perform.
        parameters = deepcopy(parameters)
        properties = parameters["properties"]
        if scope is None:
            for field in ("priority", "content", "include_read_hours"):
                del properties[field]
            del parameters["not"]
        hidden = {"mark_read"} if scope is not None else {"add", "cancel"}
        action = properties["action"]
        action["enum"] = [name for name in action["enum"] if name not in hidden]
        parameters["allOf"] = [
            rule for rule in parameters["allOf"] if rule["if"]["properties"]["action"]["const"] not in hidden
        ]
        return parameters

    async def execute(self):
        run = ContextRun.current(self)
        if run:
            inbox = run.agent.personal
            if not isinstance(inbox, ReMeInbox) or "manage_reminder" not in run.agent.job_tools:
                raise PermissionError("No authorized reminder recipient")
            if not run.read_complete and self.context.get("action") in ("add", "cancel"):
                raise PermissionError("Read all read_inbox inputs before changing reminders")
            source = run.agent.name
        elif self.kwargs.get("inbox") and self.context.get("_allowed_paths") is None:
            inbox, source = self.inbox, None
        else:
            raise PermissionError("No recipient bound")
        args = self.context.arguments
        if run and args.get("action") == "add":
            args = {**args, "batch": [ref["id"] for ref in run.refs] or run.run_id}
        if run and args.get("action") in ("add", "cancel"):
            async with run.verified():
                self.context.response.answer = await inbox.manage(source=source, **args)
        else:
            self.context.response.answer = await inbox.manage(source=source, **args)
        return self.context.response
