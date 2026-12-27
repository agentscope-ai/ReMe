"""Private, bounded, authenticated control messages over loopback."""

import asyncio
import json
import os
import secrets
import tempfile

from ..schema import FlowError

LIMIT = 4 * 1024**2


def encode(payload):
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(data) > LIMIT:
        raise FlowError("too_large")
    return data


async def send(endpoint, op, **data):
    try:
        async with asyncio.timeout(10):
            reader, writer = await asyncio.open_connection("127.0.0.1", endpoint["port"], limit=LIMIT)
            try:
                writer.write(encode(dict(op=op, token=endpoint["token"], **data)))
                await writer.drain()
                reply = json.loads(await reader.readline())
            finally:
                writer.close()
                await writer.wait_closed()
    except TimeoutError:
        raise FlowError("outcome_unknown") from None
    except (ValueError, OSError):
        raise FlowError("daemon_unavailable") from None
    if "error" in reply:
        raise FlowError(**reply["error"])
    return reply["answer"]


class Channel:
    def __init__(self, paths, callback):
        self.paths = paths
        self.callback = callback
        self.local = secrets.token_hex(32)
        self.worker = None

    async def start(self):
        self.server = await asyncio.start_server(self.receive, "127.0.0.1", 0, limit=LIMIT)
        self.port = self.server.sockets[0].getsockname()[1]
        with tempfile.NamedTemporaryFile(dir=self.paths.daemon, delete=False) as tmp:
            tmp.write(encode({"token": self.local, "port": self.port}))
        os.replace(tmp.name, self.paths.socket)

    def new_worker(self):
        self.worker = secrets.token_hex(32)
        return {"token": self.worker, "port": self.port}

    async def receive(self, reader, writer):
        try:
            try:
                msg = json.loads(await asyncio.wait_for(reader.readline(), 5))
                token = msg.pop("token")
                local = secrets.compare_digest(token, self.local)
                if not local and not (self.worker and secrets.compare_digest(token, self.worker)):
                    raise FlowError("forbidden")
                result = await self.callback(msg, local)
                reply = encode({"answer": result})
            except FlowError as error:
                reply = encode({"error": error.detail()})
            except Exception:
                reply = encode({"error": FlowError("invalid_request").detail()})
            writer.write(reply)
            await writer.drain()
        finally:
            writer.close()

    async def close(self):
        self.paths.socket.unlink(missing_ok=True)
        self.server.close()
        await self.server.wait_closed()
