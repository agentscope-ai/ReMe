"""Private-runtime isolation for the Python child and its inherited IPC pipes."""

import os
import shutil
import sys

from ....schema.file_system import FileSystemError
from ....utils.file_sandbox import PathBubbleBackend, PathSeatbeltBackend


def isolated_command(executable, bootstrap, cwd, descriptors):
    bootstrap = bootstrap.resolve()
    runtime = os.path.abspath(os.path.expanduser(executable))
    command = [runtime, "-I", "-B", "-u", str(bootstrap), *(str(fd) for fd in descriptors)]
    grants = [str(bootstrap.parent)]
    if sys.platform == "darwin":
        if not shutil.which("sandbox-exec"):
            raise FileSystemError("unsupported_platform", "Python execution requires sandbox-exec")
        backend = PathSeatbeltBackend(cwd=cwd, read_only_paths=grants, writable_paths=[cwd])
        profile = backend._profile(cwd) + "\n(deny process-fork)"
        return ["/usr/bin/sandbox-exec", "-p", profile, *command], backend._environment(cwd)
    if sys.platform.startswith("linux"):
        if not shutil.which("bwrap"):
            raise FileSystemError("unsupported_platform", "Python execution requires bubblewrap")
        backend = PathBubbleBackend(cwd=cwd, read_only_paths=grants, writable_paths=[cwd], memory_limit_mib=0)
        argv = backend._bwrap_argv(command, cwd)
        argv[1:1] = ["--preserve-fds", str(max(descriptors) - 2)]
        return argv, {}
    raise FileSystemError("unsupported_platform", "isolated Python execution is unavailable on this platform")
