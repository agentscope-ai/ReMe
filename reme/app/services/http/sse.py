import asyncio
from contextlib import aclosing

from ..restart import record_restart


async def events(iterator, *, request=None):
    async with aclosing(iterator):
        pending = None
        try:
            while True:
                if not pending:
                    pending = asyncio.create_task(anext(iterator))
                if not (await asyncio.wait([pending], timeout=15))[0]:
                    yield ": ping\n\n"
                    continue
                item = pending.result()
                pending = None
                if request is not None and item.event == "done":
                    record_restart(request, item.data)
                yield "data: " + item.model_dump_json() + "\n\n"
                if item.event == "done":
                    return
        finally:
            if pending:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
