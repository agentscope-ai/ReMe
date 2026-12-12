"""Streaming web search through DashScope."""

import asyncio
from contextlib import aclosing
from http import HTTPStatus

from ...core.registry import R
from .base import BaseSearch, SearchResult, SearchUnavailable


@R.register("dashscope")
class DashScopeSearch(BaseSearch):
    def __init__(self, *, api_key="", model="qwen3.8-flash", search_strategy="turbo", timeout=60, **kwargs):
        super().__init__(**kwargs)
        self.api_key = api_key.strip()
        self.model = model
        self.search_strategy = search_strategy
        self.timeout = timeout
        self._session = None

    async def _start(self):
        if self.api_key:
            from aiohttp import ClientSession

            self._session = ClientSession(trust_env=True)

    async def _close(self):
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def search(self, query: str) -> SearchResult:
        if not self.api_key:
            raise SearchUnavailable("DASHSCOPE_API_KEY is required")
        if self._session is None:
            raise SearchUnavailable("Web search is not started")
        from dashscope import AioMultiModalConversation

        search_info, sources, content, usage = {}, {}, [], {}
        request_id = ""
        async with asyncio.timeout(self.timeout):
            stream = await AioMultiModalConversation.call(
                api_key=self.api_key,
                session=self._session,
                model=self.model,
                messages=[{"role": "user", "content": [{"text": query}]}],
                enable_search=True,
                enable_thinking=False,
                stream=True,
                incremental_output=True,
                search_options={
                    "forced_search": True,
                    "enable_source": True,
                    "search_strategy": self.search_strategy,
                },
            )
            async with aclosing(stream):
                async for chunk in stream:
                    if chunk.status_code != HTTPStatus.OK:
                        raise RuntimeError(f"DashScope {chunk.code}: {chunk.message} (request_id={chunk.request_id})")
                    request_id = chunk.request_id or request_id
                    if any((chunk.usage or {}).values()):
                        usage = dict(chunk.usage)
                    output = chunk.output or {}
                    info = output.get("search_info") or {}
                    search_info.update({key: value for key, value in info.items() if key != "search_results"})
                    for item in info.get("search_results") or []:
                        sources.setdefault(item["url"], item)
                    for choice in output.get("choices") or []:
                        text = (choice.get("message") or {}).get("content") or []
                        if isinstance(text, str):
                            content.append(text)
                        else:
                            content.extend(part["text"] for part in text if "text" in part)

        search_info["search_results"] = list(sources.values())
        return SearchResult(search_info, "".join(content), self.model, request_id, usage)
