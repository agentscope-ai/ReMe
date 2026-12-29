"""Filter visible entries before sorting, counting and paging."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from reme_app import FlowError, Ref, register
from reme.core.schema.file_system_error import FileSystemError

from ..components.index.context import BaseContextIndex
from .search import IndexQueryStep, require_indexes


class ContextQuery(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_min_length=1,
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "anyOf": [{"required": ["harness"]}, {"required": ["session_id"]}, {"required": ["group_by"]}]
                    },
                    "then": {"properties": {"type": {"const": "session"}}},
                },
                {
                    "if": {"required": ["project_name"]},
                    "then": {"required": ["type"], "properties": {"type": {"const": "project"}}},
                },
                {
                    "if": {"required": ["agent_name"]},
                    "then": {"required": ["type"], "properties": {"type": {"const": "plugin"}}},
                },
            ]
        },
    )
    type: Literal["global", "session", "project", "plugin"] | None = Field(
        default=None,
        description="Omit for all categories. Session filters imply session.",
        json_schema_extra={"description_zh": "省略时查全部类别。指定会话筛选条件时默认查 session。"},
    )
    harness: str | None = Field(
        default=None,
        description="Exact session source, such as codex or claude_code.",
        json_schema_extra={"description_zh": "精确匹配会话来源，例如 codex 或 claude_code。"},
    )
    session_id: str | None = Field(
        default=None,
        description="Exact session ID. Add harness to distinguish sources.",
        json_schema_extra={"description_zh": "精确匹配会话 ID，加上 harness 可区分不同来源。"},
    )
    project_name: str | None = Field(
        default=None,
        description="Exact project name. Requires type=project.",
        json_schema_extra={"description_zh": "精确匹配项目名，需指定 type=project。"},
    )
    agent_name: str | None = Field(
        default=None,
        description="Plugin agent instance name. Requires type=plugin.",
        json_schema_extra={"description_zh": "插件 Agent 实例名，需指定 type=plugin。"},
    )
    group_by: Literal["harness"] | None = Field(
        default=None,
        description=(
            "Count matching sessions by source before paging. Each row "
            "contains harness and session_count. The total counts sources."
        ),
        json_schema_extra={
            "description_zh": "将筛选后的会话按来源计数，再分页。每行返回 harness 和 session_count，total 表示来源数。"
        },
    )
    page: int = Field(
        default=1,
        ge=1,
        description="Start at 1. Keep the same filters and limit when requesting the next page of a category.",
        json_schema_extra={
            "description_zh": "从 1 开始。按目标类别的 total_pages 判断是否继续，翻页时保留筛选条件和 limit。"
        },
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=20,
        description="Maximum rows per category per page. With group_by, each row represents a source.",
        json_schema_extra={"description_zh": "每类每页最多返回的条数。按来源分组时，每个来源占一条。"},
    )

    @model_validator(mode="after")
    def validate_filters(self):
        if self.harness or self.session_id or self.group_by:
            if self.type not in (None, "session"):
                raise ValueError("Expected a session query")
            self.type = "session"
        if self.project_name and self.type != "project":
            raise ValueError("project_name requires type=project")
        if self.agent_name and self.type != "plugin":
            raise ValueError("agent_name requires type=plugin")
        return self


@register("list_context_step")
class ListContextStep(IndexQueryStep):
    context_index = Ref(BaseContextIndex)

    input_model = ContextQuery

    async def execute(self, ctx):
        self.ctx = ctx
        index = self.context_index
        await require_indexes(context_index=index)
        try:
            return await index.query(ctx.request, await self.query_scope(index))
        except (ValueError, FileSystemError) as exc:
            raise FlowError("invalid_request", str(exc)) from exc
