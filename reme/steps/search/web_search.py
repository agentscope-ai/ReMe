"""Request validation and response mapping for web search."""

from ...components.search import BaseSearch, SearchUnavailable
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


@R.register("web_search_step")
class WebSearchStep(BaseStep):
    search = Ref(BaseSearch, ComponentEnum.SEARCH)

    async def execute(self):
        response = self.context.response
        value = self.context.get("query")
        query = "" if value is None else str(value).strip()
        if not query:
            response.success = False
            response.answer = "query is required"
            return response
        try:
            result = await self.search.search(query)
        except SearchUnavailable as exc:
            response.success = False
            response.answer = str(exc)
            return response
        response.answer = {"search_info": result.search_info, "content": result.content}
        response.metadata.update(model=result.model, request_id=result.request_id, usage=result.usage)
        return response
