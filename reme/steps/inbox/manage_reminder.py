"""Bind the sender from the active task or the recipient from the service Job."""

from copy import deepcopy

from ...components.context_agent.control import current_run
from ...components.inbox import ReMeInbox
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


@R.register("manage_reminder_step")
class ManageReminderStep(BaseStep):
    inbox = Ref(ReMeInbox, ComponentEnum.INBOX)

    def get_description(self, scope=None):
        return self.prompt.prompt_format(
            "manage_reminder_description", recipient=scope is None, sender=scope is not None
        )

    @staticmethod
    def get_parameters(parameters, scope):
        # The Job validates both roles. Each tool advertises only the actions it can perform.
        parameters = deepcopy(parameters)
        properties = parameters["properties"]
        hidden = {"mark_read"} if scope is not None else {"add", "cancel"}
        if scope is None:
            properties.pop("dedup_key", None)
            properties.pop("message", None)
        rules = parameters.get("allOf", [])
        rules[:] = [rule for rule in rules if rule["if"]["properties"]["action"].get("const") not in hidden]
        for schema in [parameters, *(rule["if"] for rule in rules)]:
            actions = schema["properties"].get("action", {})
            if "enum" in actions:
                actions["enum"] = [name for name in actions["enum"] if name not in hidden]
        return parameters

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
