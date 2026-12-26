"""Read Markdown front matter from one file or the direct children of a directory."""

from contextlib import aclosing

from ...components.file_system.runtime.text import utf8
from ...components.index.markdown import read_frontmatter
from ...core.registry import R
from ...schema.file_system import FileSystemError
from ._base import FileSystemStep


def _is_markdown(entry):
    return entry.kind == "file" and entry.path.name.lower().endswith(".md")


@R.register("list_frontmatter_step")
class ListFrontmatterStep(FileSystemStep):
    operation = "list_frontmatter"

    async def execute_scoped(self, scope):
        items = []
        async with self.file_system.files(scope=scope) as files:
            target = await files.stat(self.context["path"], navigation=True)
            if target.kind == "directory":
                entries = [
                    entry
                    async for entry in files.iterdir(target.path)
                    if _is_markdown(entry) and scope.allows(entry.path)
                ]
            elif _is_markdown(target):
                entries = [target]
            else:
                raise FileSystemError("invalid_path", "Expected a directory or a .md file")
            for entry in sorted(entries, key=lambda entry: entry.path):
                path = entry.path
                async with aclosing(utf8(files.read_bytes(path))) as chunks:
                    fields = await read_frontmatter(chunks, path=path)
                # Early close skips the storage backend's end-of-stream check.
                if not entry.same_observation(await files.stat(path)):
                    raise FileSystemError("file_conflict", f"file changed while reading: {path}")
                items.append({"filename": path.name, "path": str(path), "frontmatter": fields})
        self.context.response.answer = {"items": items}
        return self.context.response
