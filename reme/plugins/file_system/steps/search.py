"""Find matching files within the caller's readable workspace."""

from dataclasses import asdict
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from reme_app import FlowError, Ref, register
from reme.core.schema.file_path import RemePath, RemeUri
from reme.core import BaseStep

from ..components.index.keyword import BaseKeywordIndex
from ..components.index.tag import BaseTagIndex


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "allOf": [
                {
                    "if": {"required": ["query"], "properties": {"query": {"pattern": "\\S"}}},
                    "then": {"not": {"required": ["page"]}},
                    "else": {"not": {"required": ["context_lines"]}, "properties": {"limit": {"maximum": 1000}}},
                }
            ],
            "anyOf": [
                {"required": ["query"], "properties": {"query": {"pattern": "\\S"}}},
                {"required": ["tags"], "properties": {"tags": {"minItems": 1}}},
            ],
        },
    )
    query: Annotated[str, StringConstraints(strip_whitespace=True)] = Field(
        default="",
        description="Keywords from the body. Use Shell for regex searches or custom YAML fields.",
        json_schema_extra={"description_zh": "一个或多个正文关键词。查正则表达式或自定义 YAML 字段时用 Shell。"},
    )
    tags: list[Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"\S")]] = Field(
        default_factory=list,
        description="One nonblank tag per array item. Supply at least one tag if query is omitted.",
        json_schema_extra={"description_zh": "数组中的标签不能为空或只含空白。省略 query 时至少传一个标签。"},
    )
    tag_match: Literal["any", "all"] = Field(
        default="any",
        description="Match any tag or require all tags on one file. Applies only to tags.",
        json_schema_extra={"description_zh": "any 匹配任一标签，all 要求同一文件包含全部标签。只影响标签筛选。"},
    )
    path: RemeUri | None = Field(
        default=None,
        description=(
            "Full remefs:// URI of a file or directory, including "
            "subdirectories. Omit to search all readable indexed notes."
        ),
        json_schema_extra={
            "description_zh": "单个文件或目录的完整 remefs:// 路径，目录包含子目录。省略时搜索所有可读且已索引的笔记。"
        },
    )
    limit: int = Field(
        default=5,
        gt=0,
        description=(
            "Maximum files to return. Multiple excerpts from one "
            "file count once. For tags alone, files per page (up to 1000)."
        ),
        json_schema_extra={
            "description_zh": "最多返回的文件数，同一文件命中多段只计一次。仅按标签查时为每页文件数，最多 1000。"
        },
    )
    context_lines: int = Field(
        default=2,
        ge=0,
        description=(
            "Lines on each side of a match (default 2). Use 0 for "
            "matches only. Touching excerpts merge. Requires query."
        ),
        json_schema_extra={
            "description_zh": "每处命中前后各带的行数，默认为 2。设为 0 只看命中行，相邻或重叠的片段会合并。仅与 query 同用。"
        },
    )
    page: int = Field(
        default=1,
        gt=0,
        description="Page number for tags alone, starting at 1. With query, omit page even for the first results.",
        json_schema_extra={
            "description_zh": "仅按标签查文件时使用，页码从 1 开始。传入 query 时省略此参数，包括第 1 页。"
        },
    )

    @field_validator("tags")
    @classmethod
    def unique_tags(cls, tags):
        return list(dict.fromkeys(tags))

    @model_validator(mode="after")
    def validate_filters(self):
        if not self.query and not self.tags:
            raise ValueError("Provide a query or at least one tag")
        if self.query and "page" in self.model_fields_set:
            raise ValueError("page is only valid for tag-only searches")
        if not self.query and ("context_lines" in self.model_fields_set or self.limit > 1000):
            raise ValueError("Tag-only search allows up to 1000 files per page and no context_lines")
        return self


class IndexQueryStep(BaseStep):
    async def query_scope(self, index, path=None):
        restrictions = await index.file_system.resolve_allowed_paths(self.allowed_paths)
        scope = index.source_scope.restrict(restrictions)
        if path is not None:
            scope = scope.restrict([RemePath.parse(path)])
        return scope.with_stop_event(self.ctx.cancelled)


async def require_indexes(**indexes):
    # Without a scheduler, update only the indexes needed by this query.
    batches = {}
    for index in indexes.values():
        if index.app and not index.app.scheduler:
            await index.reconcile(batches=batches)

    missing = [name for name, index in indexes.items() if not index.source_snapshot_valid]
    if missing:
        raise FlowError("index_rebuilding", "Index rebuilding: " + ", ".join(missing))


@register("search_step")
class SearchStep(IndexQueryStep):
    input_model = SearchRequest
    operation = "search"
    keyword_index = Ref(BaseKeywordIndex)
    tag_index = Ref(BaseTagIndex)

    async def execute(self, ctx):
        self.ctx = ctx
        request = ctx.request
        query = request.query
        tags = request.tags
        indexes = {}
        if query:
            indexes["keyword_index"] = self.keyword_index
        if tags:
            indexes["tag_index"] = self.tag_index
        await require_indexes(**indexes)
        hashes = None
        if tags:
            index = self.tag_index
            tag_scope = await self.query_scope(index, request.path)
            candidates = await index.paths_for_tags(tags, match_all=request.tag_match == "all")
            if not query:
                visible = await index.live_paths(candidates, scope=tag_scope)
                start = (request.page - 1) * request.limit
                page = visible[start : start + request.limit]
                return {
                    "items": [{"path": str(p), "tags": await index.tags_for_path(p.relative)} for p in page],
                    "total_files": len(visible),
                    "total_pages": (len(visible) + request.limit - 1) // request.limit,
                    "page": request.page,
                    "range": (start + 1, start + len(page)) if page else (0, 0),
                }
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
        ctx.metadata["results"] = [asdict(hit) for hit in hits]
        ctx.metadata["counts"] = {"keyword": examined, "returned": len(hits)}
        return "\n\n".join(
            "\n".join([hit.path, *(f"[{p.start_line}-{p.end_line}] {p.content}" for p in hit.passages)]) for hit in hits
        )
