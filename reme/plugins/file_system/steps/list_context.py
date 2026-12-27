"""Filter visible entries before sorting, counting and paging."""

from reme.app import FlowError, Ref, register
from reme.schema.file_system_error import FileSystemError

from ..index.context import BaseContextIndex
from ..summary import ContextQuery
from .search import IndexQueryStep, require_indexes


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
