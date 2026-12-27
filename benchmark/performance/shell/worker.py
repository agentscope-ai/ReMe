"""A persistent ReMe worker using the same byte framing as Bash."""

import asyncio
import sys
from pathlib import Path

from reme import ReMe
from reme.plugins.file_system import CallScope, FileSystem
from reme.plugins.file_system.components.storage import LocalStorage, SQLiteStorage
from reme.plugins.file_system.schema import ShellRequest


async def serve(name):
    context = ReMe(plugins=[], workspace={"root": str(Path.cwd())})
    backend = {"local": LocalStorage, "sqlite": SQLiteStorage}[name]
    scope = CallScope(read_paths=["remefs://project"], write_paths=["remefs://project"])
    storage = backend()
    storage.app = context
    fs = FileSystem(storage=storage)
    fs.app = context
    async with storage, fs:
        for line in sys.stdin:
            result = await fs.shell(ShellRequest(cmd=line.rstrip("\n")), scope=scope)
            diagnostic = result.stderr
            if result.truncated or result.timed_out or result.error:
                diagnostic += (
                    f"Invalid result: {result.error}, truncated={result.truncated}, timeout={result.timed_out}"
                )
            paths = ",".join(sorted(path.relative for path in result.changed_paths))
            sys.stdout.buffer.write(f"{result.stdout}\0{result.exit_code} {paths}\0".encode())
            sys.stdout.buffer.flush()
            sys.stderr.buffer.write(diagnostic.encode() + b"\0")
            sys.stderr.buffer.flush()


if __name__ == "__main__":
    asyncio.run(serve(sys.argv[1]))
