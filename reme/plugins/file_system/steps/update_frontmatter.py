"""Conditionally replace one editable Markdown field without changing its body."""

from pydantic import Field, JsonValue, TypeAdapter, ValidationError

from reme.app import FlowError, Ref, Request, register
from reme.core.job_scope import current_run
from reme.core.schema.file_path import RemePath, RemeUri
from reme.core.schema.file_system_error import FileSystemError

from ..components.index.tag import BaseTagIndex
from ..documents.markdown import editable_frontmatter, render_markdown
from ..documents.summary import SUMMARY, summary_identity
from ..runtime.records import save
from .base import FileSystemStep

_JSON_VALUE = TypeAdapter(JsonValue)


def _same_value(old, new):
    """Compare JSON types too, since Python treats True and 1 as equal even inside a list."""
    if type(old) is not type(new):
        return False
    if isinstance(new, dict):
        return old.keys() == new.keys() and all(_same_value(old[k], v) for k, v in new.items())
    if isinstance(new, list):
        return len(old) == len(new) and all(_same_value(a, b) for a, b in zip(old, new, strict=True))
    return old == new


def _tag_array(index, value, *, decode):
    """Keep the first spelling of each indexed tag and reject unsearchable entries."""
    if decode:
        # Some models serialize the array again when the tool also accepts strings.
        try:
            value = _JSON_VALUE.validate_json(value, strict=True)
        except ValidationError:
            value = None
    if not isinstance(value, list):
        raise FileSystemError(
            "invalid_tags",
            f'{index.tag_key} requires a JSON array of tags. Retry with "value":["retry","restart"] '
            'without quoting the array. Use "value":[] to clear tags.',
        )
    distinct = set()
    result = []
    for i, item in enumerate(value):
        tags = index.normalize_query_tags([item])
        if not tags:
            raise FileSystemError("invalid_tags", f"{index.tag_key}[{i}] is not a searchable tag.")
        if distinct.issuperset(tags):
            continue
        distinct.update(tags)
        if len(distinct) > index.max_tags_per_file:
            raise FileSystemError(
                "invalid_tags",
                f"{index.tag_key} allows at most {index.max_tags_per_file} distinct tags after normalization.",
            )
        result.append(item)
    return result


class UpdateFrontmatterRequest(Request):
    path: RemeUri = Field(
        description="Full path to the existing Markdown file, including its filename.",
        json_schema_extra={"description_zh": "已有 Markdown 文件的完整路径，包含文件名。"},
    )
    key: str = Field(
        pattern=r"\S",
        description="Your top-level field name. Dots are literal.",
        json_schema_extra={"description_zh": "自定义顶层字段名，点号也属于字段名。"},
    )
    value: JsonValue = Field(
        description=(
            "The complete new JSON value. For tags pass an array "
            'directly, e.g. ["retry","restart"]. Use [] to clear tags.'
        ),
        json_schema_extra={"description_zh": '完整的新值。标签直接传数组，如 ["重试","重启"]，传 [] 清空标签。'},
    )


@register("update_frontmatter_step")
class UpdateFrontmatterStep(FileSystemStep):
    input_model = UpdateFrontmatterRequest
    operation = "update_frontmatter"
    tag_index = Ref(BaseTagIndex, optional=True)

    async def execute_scoped(self, scope):
        path = RemePath.parse(self.ctx.request.path)
        if not path.name.lower().endswith(".md"):
            raise FlowError("invalid_request", "Expected a Markdown file")
        key = self.ctx.request.key
        value = _JSON_VALUE.validate_python(self.ctx.request.value, strict=True)
        scope.require(path, write=True)
        config = self.file_system.workspace_dirs
        if path.name.casefold() == SUMMARY.casefold() and summary_identity(config, path.parent.child(SUMMARY)):
            raise FlowError(
                "invalid_request", "SUMMARY.md has no frontmatter. Edit the Markdown body with apply_patch."
            )
        index = self.tag_index
        if index and index.file_system is self.file_system and key == index.tag_key and index.accepts(path):
            decoded = isinstance(value, str) and current_run(self.ctx) is not None
            value = _tag_array(index, value, decode=decoded)
        async with self.file_system.files(scope=scope) as files:
            blob = await files.read_blob(path)
            fields, body = editable_frontmatter(blob.data.decode())
            changed = key not in fields or not _same_value(fields[key], value)
            if changed:
                fields[key] = value
                await save(files, path, render_markdown(fields, body), blob)
        return {"path": str(path), "changed": changed}
