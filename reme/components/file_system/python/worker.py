"""Trusted Wasmtime worker. Only the WASI interpreter evaluates caller-supplied code."""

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


def _send(kind, data):
    sys.stdout.buffer.write(HEADER.pack(kind, len(data)))
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def _read(size):
    data = sys.stdin.buffer.read(size)
    if len(data) != size:
        raise EOFError("FileSystem closed its channel")
    return data


def _receive(kind):
    tag, size = HEADER.unpack(_read(HEADER.size))
    if tag != kind:
        raise ValueError("Unexpected FileSystem message")
    return _read(size)


def execute(run, sdk, config):
    stdin = _receive(Message.STDIN)

    def host_call(data):
        if len(data) > config["message_bytes"]:
            _send(Message.LIMIT, b"Python file request is too large")
            raise ValueError("Request exceeds limit")
        _send(Message.REQUEST, data)
        return _receive(Message.RESPONSE)

    def output(chunk):
        _send(Message.STDOUT if chunk.stream == "stdout" else Message.STDERR, chunk.data)
        if chunk.cut:
            _send(Message.LIMIT, b"Python output exceeds limit")

    result = run(
        ["-u", "-c", sdk, config["code"], *config["commands"]],
        root=False,
        stdin=stdin,
        host=host_call,
        on_output=output,
        memory_bytes=config["memory_bytes"],
        output_bytes=config["output_bytes"],
        deadline_s=None,  # The parent enforces the whole request's deadline, including host calls.
    )
    if result.trapped:
        _send(Message.ERROR, b"WebAssembly execution trapped")
    else:
        _send(Message.EXIT, str(result.exit_code).encode("ascii"))


def main():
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
