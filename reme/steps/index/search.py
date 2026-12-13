"""Find matching files within the caller's readable workspace."""

from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ...components.index.keyword import BaseKeywordIndex
from ...components.index.source import STALE_SOURCE_ERRORS, matches_source
from ...components.index.tag import BaseTagIndex
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.file_path import RemePath
from ...schema.file_system_error import FileSystemError
from ..file_system._base import ScopedStep


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = ""
    tags: list[str] = Field(default_factory=list)
    tag_match: Literal["any", "all"] = "any"
    path: str | None = None
    limit: int = Field(default=5, gt=0)
    context_lines: int = Field(default=2, ge=0)
    page: int = Field(default=1, gt=0)


def logical_path(text):
    return RemePath.parse(text) if text.startswith("remefs://") else RemePath.from_relative(text.rstrip("/"))


class IndexQueryStep(ScopedStep):
    indexes = ()

    async def tool_grants(self, allowed_paths, visible):
        grants = {}
        for name in self.indexes:
            index = getattr(self, name)
            allowed = await index.file_system.map_workspace_paths(allowed_paths)
            grants[self._grant_key(index)] = index.source_scope.restrict(allowed)
        return grants

    @staticmethod
    def _grant_key(index):
        return f"{index.component_type.value}/{index.name}/{index.file_system.grant_key}"

    async def query_scope(self, index, path=None):
        restrictions = await index.file_system.map_workspace_paths(self.context.get("_allowed_paths"))
        scope = self.bound_scope(self._grant_key(index), index.source_scope.restrict(restrictions))
        if path is not None:
            scope = scope.restrict([logical_path(path)])
        return scope.with_stop_event(self.context.stop_event)


def require_indexes(response, **indexes):
    missing = [name for name, index in indexes.items() if not index.source_snapshot_valid]
    if missing:
        response.success = False
        response.answer = "Index rebuilding: " + ", ".join(missing)
        response.metadata["error"] = {"code": "index_rebuilding", "indexes": missing}
    return not missing


async def live_paths(index, scope, paths):
    # Capture the tag generation before the first await. A concurrent publication
    # must not combine an old candidate list with new tags for the same path.
    selected = {}
    for name in set(paths):
        path = logical_path(name)
        if scope.allows(path) and (source := index.sources.get(str(path))):
            selected[name] = (path, source)
    visible = []
    async with index.file_system.files(scope=scope) as files:
        for name, (path, source) in selected.items():
            try:
                if source.pending_checksum:
                    current = matches_source(source, await files.read_blob(path))
                else:
                    info = await files.stat(path)
                    current = info.kind == "file" and info.version == source.version
            except FileSystemError as exc:
                if exc.code not in STALE_SOURCE_ERRORS:
                    raise
                current = False
            if current:
                visible.append((name, str(path), source))
            else:
                index.enqueue_path(path)
    return sorted(name for name, uri, source in visible if index.sources.get(uri) is source)


@R.register("search_step")
class SearchStep(IndexQueryStep):
    indexes = ("keyword_index", "tag_index")
    keyword_index = Ref(BaseKeywordIndex, ComponentEnum.KEYWORD_INDEX)
    tag_index = Ref(BaseTagIndex, ComponentEnum.TAG_INDEX)

    async def execute(self):
        response = self.context.response
        request = SearchRequest.model_validate(self.context.arguments)
        query = request.query.strip()
        tags = list(dict.fromkeys(t.strip() for t in request.tags if t.strip()))
        if not query and not tags:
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
        if not require_indexes(response, **indexes):
            return response
        versions = None
        if tags:
            index = self.tag_index
            tag_scope = await self.query_scope(index, request.path)
            candidates = await index.paths_for_tags(tags, match_all=request.tag_match == "all")
            if not query:
                visible = await live_paths(index, tag_scope, candidates)
                start = (request.page - 1) * request.limit
                page = visible[start : start + request.limit]
                response.answer = {
                    "items": [{"path": p, "tags": await index.tags_for_path(p)} for p in page],
                    "total_files": len(visible),
                    "total_pages": (len(visible) + request.limit - 1) // request.limit,
                    "page": request.page,
                    "range": (start + 1, start + len(page)) if page else (0, 0),
                }
                return response
            if index.file_system.storage is not self.keyword_index.file_system.storage:
                raise ValueError("Combined search requires a common storage")
            # Match immutable tag versions inside BM25's ranking lock, before top-k.
            # The keyword index verifies the live source again before returning text.
            versions = {}
            for name in candidates:
                path = logical_path(name)
                if tag_scope.allows(path) and (source := index.sources.get(str(path))):
                    versions[str(path)] = (source.version, source.pending_checksum)
        scope = await self.query_scope(self.keyword_index, request.path)
        examined, hits = await self.keyword_index.search_passages(
            query, request.limit, scope=scope, context_lines=request.context_lines, source_versions=versions
        )
        response.metadata["results"] = [asdict(hit) for hit in hits]
        response.metadata["counts"] = {"keyword": examined, "returned": len(hits)}
        response.answer = "\n\n".join(
            "\n".join([hit.path, *(f"[{p.start_line}-{p.end_line}] {p.content}" for p in hit.passages)]) for hit in hits
        )
        return response
