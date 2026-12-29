"""Process boundary for one task and its synchronous children."""

import asyncio
import json
import logging
import os
import signal
import sys
import threading

from ..schema import FlowError
from ..task.catalog import TaskCatalog
from ..task.runner import run_task
from .channel import LIMIT, encode


def run(spec, report):
    catalog = TaskCatalog.restore(spec)
    cancelled = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: cancelled.set())

    def check():
        if cancelled.is_set():
            raise asyncio.CancelledError()

    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    report("ready")
    if sys.stdin.buffer.readline() != b"go\n":
        return
    # Only the launcher owns this pipe. User code receives an empty stdin.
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
        output = run_task(catalog, spec, lambda value: report("progress", value=value), check)
        report("result", value=output)
    except asyncio.CancelledError:
        report("cancelled")


def main():
    # Keep prints, logging and native output on a separate pipe from the control channel.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as control:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def report(kind, **payload):
            data = encode(dict(kind=kind, **payload))
            if len(data) > LIMIT // 4:
                raise FlowError("too_large")
            control.write(data)
            control.flush()

        try:
            run(json.loads(sys.stdin.buffer.readline()), report)
        except Exception as exc:
            report("error", code=exc.code if isinstance(exc, FlowError) else type(exc).__name__)
            raise SystemExit(1) from None


if __name__ == "__main__":
    main()
