"""Filter visible entries before sorting, counting and paging."""

from ...components.index.context import BaseContextIndex
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.context import ContextQuery
from ..index.search import IndexQueryStep, require_indexes


@R.register("list_context_step")
class ListContextStep(IndexQueryStep):
    context_index = Ref(BaseContextIndex, ComponentEnum.CONTEXT_INDEX)

    async def execute(self):
        request = ContextQuery.model_validate(self.context.arguments)
        response = self.context.response
        index = self.context_index
        if await require_indexes(response, context_index=index):
            response.answer = await index.query(request, await self.query_scope(index))
        return response
