"""Count tags in existing, authorized files."""

from ...components.index.tag import BaseTagIndex
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from .search import IndexQueryStep, live_paths, require_indexes


@R.register("list_tags_step")
class ListTagsStep(IndexQueryStep):
    operation = "list_tags"
    tag_index = Ref(BaseTagIndex, ComponentEnum.TAG_INDEX)

    async def execute(self):
        response = self.context.response
        index = self.tag_index
        if await require_indexes(response, tag_index=index):
            scope = await self.query_scope(index, self.context.get("path"))
            visible = await live_paths(index, scope, index.path_to_tags)
            options = {k: self.context[k] for k in ("page", "page_size", "order", "order_by") if k in self.context}
            response.answer = await index.list_tags(visible={p.relative for p in visible}, **options)
        return response
