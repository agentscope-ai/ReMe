# Embed ReMe in Python

Create a `ReMe` instance in a script or test that owns its workspace. Only one ReMe instance can hold a workspace at a time. If a running service already owns it, use the [HTTP API](./http_api.md).

## Call a Job {#call}

After [installing ReMe](./installation.md#install), save this as `check_memory.py` and run `python check_memory.py`. The temporary directory keeps the example separate from your notes and disappears on exit.

```python
import asyncio
from tempfile import TemporaryDirectory

from reme import ReMe


async def main():
    with TemporaryDirectory() as root:
        async with ReMe(plugins=["file-system"], workspace={"root": root}) as app:
            version = await app.call("version")
            assert version.success, version.metadata
            print(version.answer)

            result = await app.call("list_context", type="project", project_name="mailer")
            if not result.success:
                raise RuntimeError(result.metadata["error"])
            print(result.answer["project"]["items"])


asyncio.run(main())
```

Expect the ReMe version followed by `[]`. The query succeeded, but this workspace has no [project summary](./context.md) yet. For persistent use, supply a dedicated directory and keep one instance open across requests.

## Read a stream {#stream}

Define this function before `main`, then call `await check_stream(app)` inside the `async with` block.

```python
async def check_stream(app):
    async for chunk in app.stream("shell", cmd="echo ready"):
        if chunk.event == "data":
            print(chunk.data)
        elif chunk.event == "done":
            result = chunk.data
            assert result.success, result.metadata
            assert result.answer.strip() == "ready"
```

A [JobChunk](../../app/src/schema/job.py) may report progress through `data` events. A short command can yield just one `done` whose `data` is the full `Response`. An unknown Job returns `success=False` and `metadata["error"]["code"] == "not_found"`. If you break early, close the stream with `contextlib.aclosing`. The [Job setting](../../app/src/jobs/stream.py) controls whether execution is cancelled too.

## Who owns startup and shutdown? {#lifecycle}

- Entering `async with` starts dependencies. Exiting closes components in reverse order and releases the [workspace lock](../../reme/core/application/host.py). Handle startup exceptions and calls before startup separately from unsuccessful Job results.
- This example opens no port and runs no schedules. For background collection, use a [supervised service](./configuration.md#framework-jobs).
- In-process calls default to a trusted SDK identity. For external requests, call specific Jobs inside [application routes](./routes.md) to preserve the caller’s identity.
