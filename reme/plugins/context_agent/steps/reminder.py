"""The recipient and sender have independent schemas and authorization."""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, model_validator

from reme.app import FlowError, Ref, Request, register
from reme.app.schema import Actions
from reme.core.job_scope import current_run
from reme.core.step import BaseStep

from ..components.inbox.reme import ReMeInbox

_Text = Annotated[str, Field(pattern=r"\S")]
_NoticeId = Annotated[
    _Text, Field(description="Reminder identifier.", json_schema_extra={"description_zh": "提醒 ID。"})
]
_NOTICE = {"notice_id": _NoticeId}
_FILTER = {
    "notice_id": (_NoticeId | None, None),
    "status": (
        Annotated[
            Literal["pending", "read", "cancelled", "all"],
            Field(description="Filter by reminder status.", json_schema_extra={"description_zh": "按提醒状态筛选。"}),
        ]
        | None,
        None,
    ),
}


class OutboxFilter(Request):
    model_config = ConfigDict(
        json_schema_extra={
            "not": {
                "required": ["include_read_hours"],
                "anyOf": [{"required": ["status"]}, {"required": ["notice_id"]}],
            }
        }
    )
    action: Literal["list"]
    notice_id: _NoticeId | None = None
    status: Literal["pending", "read", "cancelled", "all"] | None = None
    include_read_hours: (
        Annotated[
            int,
            Field(
                strict=True,
                ge=1,
                le=24,
                description="Include reminders read during these hours.",
                json_schema_extra={"description_zh": "包含最近这些小时内已读的提醒。"},
            ),
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def filter_mode(self):
        if "include_read_hours" in self.model_fields_set and self.model_fields_set.intersection(
            {"status", "notice_id"}
        ):
            raise ValueError("Omit status and notice_id when including recent reads")
        return self


ReminderInboxRequest = Actions("ReminderInbox", list=_FILTER, mark_read=_NOTICE)
ReminderOutboxRequest = Actions(
    "ReminderOutbox",
    list=OutboxFilter,
    add={
        "priority": Annotated[
            Literal["P0", "P1", "P2"],
            Field(description="P0 is the highest priority.", json_schema_extra={"description_zh": "P0 优先级最高。"}),
        ],
        "content": Annotated[
            _Text, Field(description="Reminder text.", json_schema_extra={"description_zh": "提醒内容。"})
        ],
    },
    cancel=_NOTICE,
)


@register("reminder_inbox_step")
class ReminderInboxStep(BaseStep):
    input_model = ReminderInboxRequest
    inbox = Ref(ReMeInbox)

    async def execute(self, ctx):
        self.ctx = ctx
        if self.allowed_paths is not None or current_run(ctx):
            raise FlowError("forbidden", "No recipient bound")
        return await self.inbox.manage(**ctx.request.model_dump(exclude_none=True))


@register("reminder_outbox_step")
class ReminderOutboxStep(BaseStep):
    input_model = ReminderOutboxRequest

    async def execute(self, ctx):
        self.ctx = ctx
        run = current_run(ctx)
        if (
            not run
            or not run.agent.tool("context-agent.reminder_outbox")
            or not isinstance(run.agent.personal, ReMeInbox)
        ):
            raise FlowError("forbidden", "No authorized reminder recipient")
        inbox = run.agent.personal
        args = ctx.request.model_dump(exclude_none=True)
        if ctx.request.action == "list":
            return await inbox.manage(source=run.agent.name, **args)
        if not run.read_complete:
            raise FlowError("forbidden", "Read all read_inbox inputs before changing reminders")
        if ctx.request.action == "add":
            args["batch"] = [ref["id"] for ref in run.refs] or run.run_id
        async with run.verified():
            return await inbox.manage(source=run.agent.name, **args)
