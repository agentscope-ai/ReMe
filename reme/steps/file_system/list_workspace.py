"""Browse Studio documents through the same grants and storage as read."""

from ...core.registry import R
from ...schema.file_path import RemeUri
from ...schema.shell import StrictModel
from ._base import FileSystemStep


class ListWorkspaceRequest(StrictModel):
    path: RemeUri
    include_hidden: bool = False


@R.register("list_workspace_step")
class ListWorkspaceStep(FileSystemStep):
    async def execute(self):
        request = ListWorkspaceRequest.model_validate(self.context.arguments)
        extensions = tuple(self.kwargs["extensions"])
        limit = self.kwargs["limit"]
        items = []
        async with self.file_system.files(scope=await self.request_scope()) as files:
            async for entry in files.walk(request.path, hidden=request.include_hidden):
                if entry.kind == "file" and entry.path.name.lower().endswith(extensions):
                    timestamp = entry.mtime.timestamp() if entry.mtime else 0
                    items.append((-timestamp, str(entry.path)))
        items.sort()
        response = self.context.response
        response.answer = {"items": [path for _, path in items[:limit]], "truncated": len(items) > limit}
        return response
