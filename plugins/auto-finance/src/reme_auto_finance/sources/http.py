"""Read one feed with bounded retries for transient failures."""

import asyncio

import httpx


async def get(url, *, raw=False, parse_float=float, before_attempt=None, **options):
    # Loading the TLS trust store can block the event loop.
    async with await asyncio.to_thread(httpx.AsyncClient, timeout=20) as client:
        for attempt in range(3):
            if before_attempt is not None:
                # A retry also consumes the provider's quota.
                await before_attempt()
            try:
                response = await client.get(url, **options)
            except httpx.TransportError:
                if attempt == 2:
                    raise
            else:
                if response.status_code == 200:
                    if raw:
                        return response.content
                    return await asyncio.to_thread(response.json, parse_float=parse_float)
                if attempt == 2 or (response.status_code not in (408, 429) and not response.is_server_error):
                    raise ValueError(f"Unexpected feed status {response.status_code}")
            await asyncio.sleep(0.4 * 2**attempt)
