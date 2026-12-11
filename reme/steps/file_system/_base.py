"""Shared request validation and response handling for FileSystem Steps."""

from ..base_step import BaseStep, Ref
from ...components.file_system import BaseFileSystem, CallScope
from ...enumeration import ComponentEnum
from ...schema.file_system import FileSystemError


class FileSystemStep(BaseStep):
    file_system = Ref(BaseFileSystem, ComponentEnum.FILE_SYSTEM)
    request_model = None
    operation = ""

    async def execute(self):
        assert self.context is not None
        key = self.kwargs.get("request_key")
        payload = (
            self.context[key]
            if key
            else {
                name: value
                for name, value in self.context.data.items()
                if not name.startswith("_") and name != "tool_context_id"
            }
        )
        request = self.request_model.model_validate(payload)
        scope = CallScope.from_config(
            read_paths=self.kwargs.get("read_paths", []),
            write_paths=self.kwargs.get("write_paths", []),
            commands=self.kwargs.get("commands"),
            ops=self.kwargs.get("ops"),
        )
        scope = scope.restrict(self.context.get("_allowed_paths")).with_stop_event(self.context.stop_event)
        response = self.context.response
        try:
            result = await getattr(self.file_system, self.operation)(request, scope=scope)
        except FileSystemError as exc:
            response.success = False
            response.answer = exc.message
            response.metadata["file_system"] = {"error": exc.as_dict()}
            return response
        data = result.model_dump(mode="json")
        if self.operation in ("shell", "python"):
            response.success = result.exit_code == 0
            response.answer = result.render_text()
            response.metadata["reme_" + self.operation] = data
        else:
            response.answer = data
            response.metadata["file_system"] = {k: v for k, v in data.items() if k != "image_url"}
        return response
