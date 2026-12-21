"""Conditionally replace one editable Markdown field without changing its body."""

import json

from ...components.context_agent import overviews
from ...components.context_agent.control import current_run
from ...components.file_system.records import save
from ...components.index.markdown import editable_frontmatter, render_markdown
from ...components.index.tag import BaseTagIndex
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.file_path import RemePath
from ...schema.file_system import FileSystemError
from ._base import FileSystemStep


@R.register("update_frontmatter_step")
class UpdateFrontmatterStep(FileSystemStep):
    operation = "update_frontmatter"
    tag_index = Ref(BaseTagIndex, ComponentEnum.TAG_INDEX)

    def normalize(self, key, value):
        if key == "description" and isinstance(value, str):
            return value
        if key == self.tag_index.tag_key:
            # Some models encode the array a second time in the string-or-array value field.
            if isinstance(value, str) and value.lstrip().startswith("["):
                value = json.loads(value)
            if not isinstance(value, list):
                raise ValueError(f"Pass {key} as a JSON array of strings")
            if any(not isinstance(tag, str) or not self.tag_index.normalize_tags([tag]) for tag in value):
                raise ValueError("Invalid tag")
            tags = self.tag_index.normalize_query_tags(value)
            if len(tags) > self.tag_index.max_tags_per_file:
                raise ValueError("Too many tags")
            return tags
        raise ValueError("Invalid or protected frontmatter field")

    async def execute_scoped(self, scope):
        path = RemePath.parse(self.context["path"])
        if not path.name.lower().endswith(".md"):
            raise ValueError("Expected a Markdown file")
        key = self.context["key"]
        value = self.normalize(key, self.context["value"])
        run = current_run(self)
        scope.require(path, write=True)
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
            expected = (
                run.identity if run and run.path == path else overviews.identity(self.app_context.app_config, path)
            )
            if expected:
                overviews.validate(fields, expected)
            changed = fields.get(key) != value
            version = blob.version
            if changed:
                fields[key] = value
                version = await save(files, path, render_markdown(fields, body), blob)
        self.context.response.answer = {"path": str(path), "version": version, "changed": changed}
        return self.context.response
