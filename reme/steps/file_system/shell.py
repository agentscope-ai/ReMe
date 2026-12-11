"""Run ReMe's registered file-command language, without a system shell."""

from ...core.registry import R
from ...schema.shell import ShellRequest
from ._base import FileSystemStep


@R.register("fs_shell_step")
class ShellStep(FileSystemStep):
    operation, request_model = "shell", ShellRequest
