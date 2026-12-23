"""Conditionally replace one editable Markdown field without changing its body."""

from pydantic import JsonValue, TypeAdapter

from ...components.file_system.records import save
from ...components.index.markdown import editable_frontmatter, render_markdown
from ...core.registry import R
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


@R.register("update_frontmatter_step")
class UpdateFrontmatterStep(FileSystemStep):
    operation = "update_frontmatter"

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
        return self.context.response
