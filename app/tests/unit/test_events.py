import asyncio
from unittest.mock import AsyncMock

from reme_app.core import Caller
from reme_app.core.events import EventBus


async def test_events_preserve_each_publishers_scope():
    from reme_app.core.access import current_caller
    from reme_app.core.events import EventBus

    bus = EventBus("demo")
    observed = []

    async def listener(event):
        observed.append(current_caller.get())
        if event.attributes["cancel"]:
            raise asyncio.CancelledError

    bus.subscribe("probe", listener)
    callers = [Caller("owner"), Caller("reader", protocol="http")]
    for caller in callers:
        token = current_caller.set(caller)
        try:
            bus.publish("probe", cancel=caller is callers[0])
        finally:
            current_caller.reset(token)
    await bus.close()
    assert observed == callers
    assert bus.failed == 1


async def test_stopping_components_cannot_restart_event_delivery():
    bus = EventBus("demo")
    listener = AsyncMock()
    bus.subscribe("stopping", listener)
    bus.publish("stopping")
    await bus.close()
    bus.publish("stopping")
    assert bus.worker is None
    listener.assert_awaited_once()
    bus.open()
    bus.publish("stopping")
    await bus.close()
    assert listener.await_count == 2


async def test_shutdown_after_listener_handles_cancellation(monkeypatch):
    bus = EventBus("demo")
    started = asyncio.Event()
    cleaned = asyncio.Event()
    remaining = AsyncMock()

    async def listener(event):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            cleaned.set()

    bus.subscribe("slow", listener)
    bus.subscribe("*", remaining)
    bus.publish("slow")
    bus.publish("queued")
    await asyncio.wait_for(started.wait(), 2)
    # Expire the drain deadline while the listener is still running.
    monkeypatch.setattr(bus.queue, "join", AsyncMock(side_effect=TimeoutError))
    await asyncio.wait_for(bus.close(), 1)
    assert cleaned.is_set()
    assert bus.dropped == 1
    remaining.assert_not_awaited()
    bus.open()
    bus.publish("new")
    await bus.close()
    remaining.assert_awaited_once()
    assert remaining.await_args.args[0].type == "new"
