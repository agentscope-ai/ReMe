"""Bounded pipes with explicit reader close and ordinary EOF."""

import asyncio
from collections import deque


class EarlyClose(Exception):
    pass


class Pipe:
    def __init__(self, call):
        self.call = call
        self.chunks = deque()
        self.condition = asyncio.Condition()
        self.eof = False
        self.closed = False
        self.delivered = 0
        self.acknowledged = 0

    async def write(self, data):
        for offset in range(0, len(data), 65536):
            chunk = data[offset : offset + 65536]
            async with self.condition:
                await self.condition.wait_for(lambda: len(self.chunks) < 8 or self.closed)
                if self.closed:
                    raise EarlyClose()
                self.call.consume("max_pipe_bytes", len(chunk))
                self.chunks.append(chunk)
                sequence = self.delivered + len(self.chunks)
                self.condition.notify_all()
                # Requesting the next chunk acknowledges processing this one.
                # A reader that stops within a native batch closes instead.
                await self.condition.wait_for(lambda: self.acknowledged >= sequence or self.closed)
                if self.closed:
                    raise EarlyClose()

    async def finish(self):
        async with self.condition:
            self.eof = True
            self.condition.notify_all()

    def __aiter__(self):
        return self

    async def __anext__(self):
        async with self.condition:
            self.acknowledged = self.delivered
            self.condition.notify_all()
            await self.condition.wait_for(lambda: self.chunks or self.eof or self.closed)
            if self.closed or not self.chunks:
                raise StopAsyncIteration
            chunk = self.chunks.popleft()
            self.delivered += 1
            self.condition.notify_all()
            return chunk

    async def aclose(self):
        async with self.condition:
            self.closed = True
            self.chunks.clear()
            self.condition.notify_all()


class OutputCollector:
    def __init__(self, limit):
        self.limit, self.data, self.truncated = limit, bytearray(), False

    async def write(self, data):
        remaining = self.limit - len(self.data)
        self.data.extend(data[:remaining])
        self.truncated |= len(data) > remaining

    def text(self):
        encoded = self.data.decode("utf-8", errors="replace").encode()
        self.truncated |= len(encoded) > self.limit
        return encoded[: self.limit].decode("utf-8", errors="ignore")
