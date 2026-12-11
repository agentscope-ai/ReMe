"""Run an isolated Python script with a scoped ReMe RPC proxy."""

from ...core.registry import R
from ...schema.python_execution import PythonRequest
from ..shell._base import FileSystemStep


@R.register("file_system_python_step")
class PythonStep(FileSystemStep):
    operation, request_model = "python", PythonRequest
