"""Register the public FileSystem Steps."""

from .execution import PythonStep, ShellStep
from .list_workspace import ListWorkspaceStep
from .operations import EditStep, PatchStep, ReadStep, ViewImageStep, WriteStep
from .transfer import DownloadStep, UploadStep

__all__ = [
    "DownloadStep",
    "EditStep",
    "ListWorkspaceStep",
    "PatchStep",
    "PythonStep",
    "ReadStep",
    "ShellStep",
    "UploadStep",
    "ViewImageStep",
    "WriteStep",
]
