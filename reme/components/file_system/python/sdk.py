"""Standard-library-only command bindings loaded in each WASI guest."""

import base64
import json
import sys
from functools import partial
from types import SimpleNamespace

from _host import call


class CommandResult(str):
    """Standard output as text, with the remaining ShellResult fields as attributes."""

    def __new__(cls, stdout, **metadata):
        result = super().__new__(cls, stdout)
        result.__dict__.update(metadata)
        return result


def command(name, /, *args, stdin=None):
    if not all(isinstance(arg, str) for arg in args):
        raise TypeError("Command arguments must be strings")
    if isinstance(stdin, str):
        stdin = stdin.encode()
    if stdin is not None:
        stdin = base64.b64encode(stdin).decode("ascii")
    request = json.dumps({"argv": [name, *args], "stdin": stdin}, ensure_ascii=False).encode()
    return CommandResult(**json.loads(call(request)))


if __name__ == "__main__":
    _, code, *commands = sys.argv
    sys.argv = ["<reme_python>"]
    reme = SimpleNamespace(**{name: partial(command, name) for name in commands})
    exec(compile(code, "<reme_python>", "exec"), {"__name__": "__main__", "reme": reme})
