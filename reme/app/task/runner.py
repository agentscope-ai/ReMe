"""One execution per child. No Application, scheduler or inherited control endpoint."""

import asyncio
import importlib
import json
import logging
import os
import signal
import sys
import threading

from ..config.plan import RuntimePlan
from ..daemon.channel import LIMIT, encode
from ..schema import FlowError
from .base import TaskContext


async def run(spec, report):
    app = getattr(importlib.import_module(spec["module"]), spec["name"])
    plan = RuntimePlan.restore(app, spec["plan"])
    registry, settings = plan.registry, plan.config
    if plan.snapshot(spec["task"]) != spec["snapshot"]:
        raise FlowError("version_unavailable")
    cls = registry.get("task", spec["task"])
    args = cls.input_model.model_validate(spec["args"])
    cancelled = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, cancelled.set)

    def check():
        if cancelled.is_set():
            raise asyncio.CancelledError()

    def progress(data=None, **fields):
        check()
        report("progress", value=data if data is not None else fields)

    paths = plan.paths
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    ctx = TaskContext(
        spec["id"],
        paths,
        settings,
        logging.getLogger(paths.app_name),
        progress,
        check,
        registry,
        app.app_settings(settings),
        spec["task"],
        spec.get("schedule_name"),
        args,
    )
    report("ready")
    if sys.stdin.buffer.readline() != b"go\n":
        return
    # Only this pipe belongs to the direct launcher. User code receives an empty stdin.
    watcher = os.dup(sys.stdin.fileno())
    with open(os.devnull, "rb") as source:
        os.dup2(source.fileno(), sys.stdin.fileno())

    def parent_closed():
        try:
            if os.read(watcher, 1) == b"":
                os.killpg(os.getpgrp(), signal.SIGKILL)
        finally:
            os.close(watcher)

    threading.Thread(target=parent_closed, daemon=True).start()
    try:
        try:
            # Keep the event loop free to handle cancellation while synchronous task code runs.
            output = await asyncio.to_thread(cls().execute, ctx)
        finally:
            await ctx.graph.close()
        report("result", value=output)
    except asyncio.CancelledError:
        report("cancelled")


def main():
    # Keep prints, logging and native output on a separate pipe from the control channel.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as control:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def report(kind, **payload):
            data = encode(dict(kind=kind, **payload))
            # A status reply must fit the last progress and the result in a single message.
            if len(data) > LIMIT // 4:
                raise FlowError("too_large")
            control.write(data)
            control.flush()

        try:
            asyncio.run(run(json.loads(sys.stdin.buffer.readline()), report))
        except Exception as exc:
            report("error", code=exc.code if isinstance(exc, FlowError) else type(exc).__name__)
            raise SystemExit(1) from None


if __name__ == "__main__":
    main()
