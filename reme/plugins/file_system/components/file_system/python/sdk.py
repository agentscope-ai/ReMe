"""Literal Shell arguments in, plain standard output out."""

import base64
import json
import sys
from functools import partial
from subprocess import CalledProcessError

from _host import call


class _CommandError(CalledProcessError):
    """Only errors raised by these bindings propagate the command status to the runner."""


class Shell:
    """Keep the last status like $? and expose only granted commands in vars(reme)."""

    __slots__ = ("exit_code", "__dict__")

    def __init__(self, commands):
        self.exit_code = 0
        for name in commands:
            setattr(self, name, partial(self._command, name))

    def _command(self, name, /, *args, stdin=None):
        if not all(isinstance(arg, str) for arg in args):
            raise TypeError("Command arguments must be strings")
        if isinstance(stdin, str):
            stdin = stdin.encode()
        if stdin is not None:
            stdin = base64.b64encode(stdin).decode("ascii")
        argv = [name, *args]
        request = json.dumps({"argv": argv, "stdin": stdin}).encode()
        header, streams = call(request).split(b"\n", 1)
        result = json.loads(header)
        offset = result["stderr_bytes"]
        stderr = streams[:offset].decode()
        stdout = streams[offset:].decode()
        self.exit_code = result["exit_code"]
        # The executor distinguishes command errors from ordinary negative results.
        if result["error"]:
            raise _CommandError(self.exit_code, argv, output=stdout, stderr=stderr)
        if stderr:
            sys.stderr.write(stderr)
        return stdout


if __name__ == "__main__":
    _, code, *commands = sys.argv
    sys.argv = ["<reme_python>"]
    try:
        exec(compile(code, "<reme_python>", "exec"), {"__name__": "__main__", "reme": Shell(commands)})
    except _CommandError as exc:
        sys.stderr.write(exc.stderr)
        raise SystemExit(exc.returncode) from None
