"""Worker protocol for a WASI interpreter or a server-authorized host process."""

import json
import struct
import sys
from enum import IntEnum
from pathlib import Path


class Message(IntEnum):
    PREPARE = 1
    START = 2
    STDIN = 3
    REQUEST = 4
    RESPONSE = 5
    STDOUT = 6
    STDERR = 7
    EXIT = 8
    LIMIT = 9
    ERROR = 10


HEADER = struct.Struct("!BI")


def packet(kind, data):
    return HEADER.pack(kind, len(data)) + data


_input = sys.stdin.buffer
_output = sys.stdout.buffer


def _send(kind, data):
    _output.write(HEADER.pack(kind, len(data)))
    _output.write(data)
    _output.flush()


def _read(size):
    data = _input.read(size)
    if len(data) != size:
        raise EOFError("FileSystem closed its channel")
    return data


def _receive(kind):
    tag, size = HEADER.unpack(_read(HEADER.size))
    if tag != kind:
        raise ValueError("Unexpected FileSystem message")
    return _read(size)


def execute(run, sdk, config):
    from wasi_python import _outputs

    stdin = _receive(Message.STDIN)
    open_capture = _outputs._capture
    capture = None

    def host_call(data):
        if len(data) > config["message_bytes"]:
            _send(Message.LIMIT, b"Python file request is too large")
            raise ValueError("Request exceeds limit")
        # The guest is paused. Deliver every preceding write before the parent
        # can authorize a mutation, including an incomplete UTF-8 sequence.
        capture.settle()
        _send(Message.REQUEST, data)
        return _receive(Message.RESPONSE)

    def output(stream, data, cut):
        _send(Message.STDOUT if stream == "stdout" else Message.STDERR, data)
        if cut:
            _send(Message.LIMIT, b"Python output exceeds limit")

    def capture_output(wasi, stdout, stderr):
        nonlocal capture
        # on_output queues delivery after capture. Write frames directly so
        # settle() also waits for delivery to the worker's protocol stream.
        stdout.sink = stderr.sink = output
        if config["merge_stderr"]:
            capture = _outputs._CallbackCapture(stdout, stdout)
            capture.open(wasi)
        else:
            capture = open_capture(wasi, stdout, stderr)
        return capture

    # wasi-python 0.1.8 exposes neither a drain barrier nor 2>&1 in run().
    # This isolated worker executes one guest at a time.
    try:
        _outputs._capture = capture_output
        result = run(
            ["-u", "-c", sdk, config["code"], *config["commands"]],
            root=False,
            stdin=stdin,
            host=host_call,
            memory_bytes=config["memory_bytes"],
            output_bytes=config["output_bytes"],
            deadline_s=None,  # The parent enforces the whole request's deadline, including host calls.
        )
    finally:
        _outputs._capture = open_capture
    if result.trapped:
        _send(Message.ERROR, b"WebAssembly execution trapped")
    else:
        _send(Message.EXIT, str(result.exit_code).encode("ascii"))


def run_host():
    """Run one command on the host only after explicit server authorization."""
    import io
    import runpy
    import traceback
    from types import ModuleType

    config = json.loads(_receive(Message.START))
    stdin = _receive(Message.STDIN)

    class Output(io.RawIOBase):
        def __init__(self, kind):
            self.kind = kind

        def writable(self):
            return True

        def write(self, data):
            _send(self.kind, data)
            return len(data)

    def call(request):
        _send(Message.REQUEST, request)
        return _receive(Message.RESPONSE)

    bridge = ModuleType("_host")
    bridge.call = call
    sys.modules["_host"] = bridge
    sys.stdin = io.TextIOWrapper(io.BytesIO(stdin), encoding="utf-8")
    sys.stdout = io.TextIOWrapper(Output(Message.STDOUT), encoding="utf-8", newline="\n", write_through=True)
    sys.stderr = io.TextIOWrapper(Output(Message.STDERR), encoding="utf-8", newline="\n", write_through=True)
    sys.argv = ["<reme_python>", config["code"], *config["commands"]]
    status = 0
    try:
        runpy.run_path(str(Path(__file__).with_name("sdk.py")), run_name="__main__")
    except SystemExit as exc:
        status = (exc.code or 0) if isinstance(exc.code, (int, type(None))) else 1
    except BaseException:
        traceback.print_exc()
        status = 1
    _send(Message.EXIT, str(status).encode("ascii"))


def main():
    if sys.argv[1:] == ["--host"]:
        return run_host()

    from wasi_python import run

    sdk = Path(__file__).with_name("sdk.py").read_text(encoding="utf-8")
    while header := sys.stdin.buffer.read(HEADER.size):
        kind, size = HEADER.unpack(header)
        if kind == Message.PREPARE and size == 0:
            prepared = run(["-c", "pass"], root=False, memory_bytes=256 * 1024 * 1024)
            if prepared.trapped or prepared.exit_code:
                raise RuntimeError("WASI initialization failed")
            _send(Message.PREPARE, b"")
        elif kind == Message.START:
            execute(run, sdk, json.loads(_read(size)))
        else:
            raise ValueError("Unexpected sandbox command")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        _send(
            Message.ERROR,
            ("Python sandbox unavailable: " + type(error).__name__).encode("ascii"),
        )
