"""Count tags in existing, authorized files."""

from typing import Literal

from pydantic import Field

from reme_app import Ref, Request, register
from reme.core.schema.file_path import RemeUri

from ..components.index.tag import BaseTagIndex
from .search import IndexQueryStep, require_indexes


class TagRequest(Request):
    page: int = Field(
        default=1,
        ge=1,
        description="Page number in the sorted tag list, starting at 1.",
        json_schema_extra={"description_zh": "排序后的标签列表页码，从 1 开始。"},
    )
    page_size: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of distinct tags per page. Each count covers the full selected scope.",
        json_schema_extra={"description_zh": "每页最多返回多少个不同标签。每个标签的文件数按整个查询范围统计。"},
    )
    order_by: Literal["tag", "file_count"] = Field(
        default="tag",
        description="Sort by tag name or file count. Ties in file count use ascending tag name.",
        json_schema_extra={
            "description_zh": "tag 按标签名排序，file_count 按文件数排序。文件数相同时按标签名升序排列。"
        },
    )
    order: Literal["asc", "desc"] | None = Field(
        default=None,
        description="Defaults to ascending names or highest file count first. Use asc with file_count for rare tags.",
        json_schema_extra={
            "description_zh": "标签名默认升序，文件数默认降序。查少用的标签时，搭配 file_count 传 asc。"
        },
    )
    path: RemeUri | None = Field(
        default=None,
        description=(
            "Full remefs:// URI of one file or a directory and " "its descendants. Omit for all readable indexed notes."
        ),
        json_schema_extra={
            "description_zh": "单个文件或目录的完整 remefs:// 路径，目录包含子目录。省略时统计所有可读且已索引的笔记。"
        },
    )


@register("list_tags_step")
class ListTagsStep(IndexQueryStep):
    operation = "list_tags"
    tag_index = Ref(BaseTagIndex)

    input_model = TagRequest

    async def execute(self, ctx):
        self.ctx = ctx
        index = self.tag_index
        await require_indexes(tag_index=index)
        scope = await self.query_scope(index, ctx.request.path)
        return await index.list_tags(scope=scope, **ctx.request.model_dump(exclude={"path"}, exclude_none=True))
