"""Find matching files within the caller's readable workspace."""

from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ...components.index.keyword import BaseKeywordIndex
from ...components.index.tag import BaseTagIndex
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.file_path import RemePath, RemeUri
from ..file_system._base import ScopedStep


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = ""
    tags: list[str] = Field(default_factory=list)
    tag_match: Literal["any", "all"] = "any"
    path: RemeUri | None = None
    limit: int = Field(default=5, gt=0)
    context_lines: int = Field(default=2, ge=0)
    page: int = Field(default=1, gt=0)


class IndexQueryStep(ScopedStep):
    async def query_scope(self, index, path=None):
        restrictions = await index.file_system.map_workspace_paths(self.context.get("_allowed_paths"))
        scope = index.source_scope.restrict(restrictions)
        if path is not None:
            scope = scope.restrict([RemePath.parse(path)])
        return self.request_grant(index.file_system, scope)


async def require_indexes(response, **indexes):
    # Without a scheduler, update only the indexes needed by this query.
    batches = {}
    for index in indexes.values():
        if index.app_context and not index.app_context.schedule_cron:
            await index.reconcile(batches=batches)

    missing = [name for name, index in indexes.items() if not index.source_snapshot_valid]
    if missing:
        response.success = False
        response.answer = "Index rebuilding: " + ", ".join(missing)
        response.metadata["error"] = {"code": "index_rebuilding", "indexes": missing}
    return not missing


@R.register("search_step")
class SearchStep(IndexQueryStep):
    operation = "search"
    keyword_index = Ref(BaseKeywordIndex, ComponentEnum.KEYWORD_INDEX)
    tag_index = Ref(BaseTagIndex, ComponentEnum.TAG_INDEX)

    async def execute(self):
        response = self.context.response
        request = SearchRequest.model_validate(self.context.arguments)
        query = request.query.strip()
        tags = list(dict.fromkeys(t.strip() for t in request.tags))
        if not query and not any(tags):
            raise ValueError("Provide a query or at least one tag")
        if query and "page" in request.model_fields_set:
            raise ValueError("page is only valid for tag-only searches")
        if not query and ("context_lines" in request.model_fields_set or request.limit > 1000):
            raise ValueError("Tag-only search allows up to 1000 files per page and no context_lines")
        indexes = {}
        if query:
            indexes["keyword_index"] = self.keyword_index
        if tags:
            indexes["tag_index"] = self.tag_index
        if not await require_indexes(response, **indexes):
            return response
        hashes = None
        if tags:
            index = self.tag_index
            tag_scope = await self.query_scope(index, request.path)
            candidates = await index.paths_for_tags(tags, match_all=request.tag_match == "all")
            if not query:
                visible = await index.live_paths(candidates, scope=tag_scope)
                start = (request.page - 1) * request.limit
                page = visible[start : start + request.limit]
                response.answer = {
                    "items": [{"path": str(p), "tags": await index.tags_for_path(p.relative)} for p in page],
                    "total_files": len(visible),
                    "total_pages": (len(visible) + request.limit - 1) // request.limit,
                    "page": request.page,
                    "range": (start + 1, start + len(page)) if page else (0, 0),
                }
                return response
            if index.file_system.storage is not self.keyword_index.file_system.storage:
                raise ValueError("Combined search requires a common storage")
            # Match immutable tag hashes inside BM25's ranking lock, before top-k.
            # The keyword index verifies the live source again before returning text.
            hashes = {
                str(path): source.content_hash for path, source in index.scoped_sources(candidates, scope=tag_scope)
            }
        scope = await self.query_scope(self.keyword_index, request.path)
        examined, hits = await self.keyword_index.search_passages(
            query, request.limit, scope=scope, context_lines=request.context_lines, source_hashes=hashes
        )
        response.metadata["results"] = [asdict(hit) for hit in hits]
        response.metadata["counts"] = {"keyword": examined, "returned": len(hits)}
        response.answer = "\n\n".join(
            "\n".join([hit.path, *(f"[{p.start_line}-{p.end_line}] {p.content}" for p in hit.passages)]) for hit in hits
        )
        return response
