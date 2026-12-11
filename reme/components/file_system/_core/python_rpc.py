"""Bounded JSON frames over inherited anonymous pipes; no network listener."""

import asyncio
import json
import os
import struct
from contextlib import suppress

from ....schema.file_system import FileSystemError


class PipeChannel:
    def __init__(self, reader, writer, maximum, chunk_bytes, message_bytes):
        self.reader, self.writer, self.maximum = reader, writer, maximum
        self.chunk_bytes, self.message_bytes = chunk_bytes, message_bytes
        os.set_blocking(reader, False)
        os.set_blocking(writer, False)

    async def _ready(self, descriptor, *, write=False):
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        def ready():
            if not future.done():
                future.set_result(None)

        add, remove = (loop.add_writer, loop.remove_writer) if write else (loop.add_reader, loop.remove_reader)
        add(descriptor, ready)
        try:
            await future
        finally:
            remove(descriptor)

    async def _read(self, count):
        data = bytearray()
        while len(data) < count:
            try:
                chunk = os.read(self.reader, count - len(data))
            except BlockingIOError:
                await self._ready(self.reader)
                continue
            if not chunk:
                raise EOFError("Python RPC disconnected")
            data.extend(chunk)
        return bytes(data)

    async def _frame(self, maximum):
        length = struct.unpack("!I", await self._read(4))[0]
        if length > maximum:
            raise FileSystemError("limit_exceeded", "RPC frame exceeds its limit")
        return await self._read(length)

    async def receive(self):
        try:
            value = json.loads(await self._frame(self.maximum))
            if isinstance(value, dict) and value.get("type") == "chunks":
                length = value.get("length")
                if set(value) != {"type", "length"} or type(length) is not int or not 0 < length <= self.message_bytes:
                    raise FileSystemError("limit_exceeded", "RPC message exceeds its limit")
                data = bytearray()
                while len(data) < length:
                    chunk = await self._frame(min(self.chunk_bytes, length - len(data)))
                    if not chunk:
                        raise FileSystemError("invalid_rpc", "empty RPC data chunk")
                    data.extend(chunk)
                value = json.loads(data)
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise FileSystemError("invalid_rpc", "invalid RPC JSON frame") from exc
        if not isinstance(value, dict):
            raise FileSystemError("invalid_rpc", "RPC frame must be an object")
        return value

    async def send(self, value):
        data = json.dumps(value, ensure_ascii=False, default=str, allow_nan=False).encode()
        if len(data) > self.message_bytes:
            raise FileSystemError("limit_exceeded", "RPC message exceeds its limit")
        if len(data) <= self.maximum:
            await self._send_frame(data)
        else:
            await self._send_frame(json.dumps({"type": "chunks", "length": len(data)}).encode())
            for offset in range(0, len(data), self.chunk_bytes):
                await self._send_frame(data[offset : offset + self.chunk_bytes])

    async def _send_frame(self, data):
        pending = memoryview(struct.pack("!I", len(data)) + data)
        while pending:
            try:
                count = os.write(self.writer, pending)
            except BlockingIOError:
                await self._ready(self.writer, write=True)
                continue
            pending = pending[count:]

    def close(self):
        for descriptor in (self.reader, self.writer):
            with suppress(OSError):
                os.close(descriptor)
