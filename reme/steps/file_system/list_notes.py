"""List Markdown notes directly in a visible workspace directory."""

from contextlib import aclosing

from ...components.file_system.runtime.text import utf8
from ...components.index.markdown import read_frontmatter
from ...core.registry import R
from ...schema.file_system import FileSystemError
from ._base import FileSystemStep


@R.register("list_notes_step")
class ListNotesStep(FileSystemStep):
    operation = "list_notes"

    async def execute_scoped(self, scope):
        items = []
        async with self.file_system.files(scope=scope) as files:
            notes = [
                entry
                async for entry in files.iterdir(self.context["path"])
                if entry.kind == "file" and entry.path.name.lower().endswith(".md") and scope.allows(entry.path)
            ]
            for note in sorted(notes, key=lambda entry: entry.path):
                path = note.path
                async with aclosing(utf8(files.read_bytes(path))) as chunks:
                    fields = await read_frontmatter(chunks, path=path)
                # Early close skips the storage backend's end-of-stream check.
                if (await files.stat(path)).version != note.version:
                    raise FileSystemError("file_conflict", f"file changed while reading: {path}")
                items.append({"path": str(path), "name": fields.name or path.name, "description": fields.description})
        self.context.response.answer = {"items": items}
        return self.context.response
