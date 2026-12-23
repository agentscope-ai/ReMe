"""Conditionally replace one editable Markdown field without changing its body."""

from pydantic import JsonValue, TypeAdapter, ValidationError

from ...components.context_agent import ContextRun
from ...components.file_system.records import save
from ...components.index.markdown import editable_frontmatter, render_markdown
from ...components.index.tag import BaseTagIndex
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.context import SUMMARY, summary_identity
from ...schema.file_path import RemePath
from ...schema.file_system import FileSystemError
from ._base import FileSystemStep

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


@R.register("update_frontmatter_step")
class UpdateFrontmatterStep(FileSystemStep):
    operation = "update_frontmatter"
    tag_index = Ref(BaseTagIndex, ComponentEnum.TAG_INDEX, optional=True)

    async def execute_scoped(self, scope):
        path = RemePath.parse(self.context["path"])
        if not path.name.lower().endswith(".md"):
            raise ValueError("Expected a Markdown file")
        key = self.context["key"]
        value = _JSON_VALUE.validate_python(self.context["value"], strict=True)
        scope.require(path, write=True)
        config = self.app_context.app_config
        if (
            config.components.get("context_agent")
            and path.name.casefold() == SUMMARY.casefold()
            and summary_identity(config, path.parent.child(SUMMARY))
        ):
            raise ValueError("SUMMARY.md has no frontmatter. Edit the Markdown body with apply_patch.")
        index = self.tag_index
        decoded = False
        if index and index.file_system is self.file_system and key == index.tag_key and index.accepts(path):
            decoded = isinstance(value, str) and ContextRun.current(self) is not None
            value = _tag_array(index, value, decode=decoded)
        async with self.file_system.files(scope=scope) as files:
            blob = await files.read_blob(path)
            version = self.context.get("expected_version")
            if version is not None and version != blob.version:
                raise FileSystemError(
                    "file_conflict",
                    "File version changed. Check the latest note before retrying the field update.",
                    expected_version=version,
                    current_version=blob.version,
                )
            fields, body = editable_frontmatter(blob.data.decode())
            changed = key not in fields or not _same_value(fields[key], value)
            version = blob.version
            if changed:
                fields[key] = value
                version = await save(files, path, render_markdown(fields, body), blob)
        self.context.response.answer = {"path": str(path), "version": version, "changed": changed}
        if decoded:
            self.context.response.answer["decoded_tags"] = value
        return self.context.response
