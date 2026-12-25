"""Own one HTTP worker at a time and reap it before exiting or replacing it."""

import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress

import psutil

from ..config import resolve_app_config
from ..constants import DEFAULT_MCP_PATH, REME_API_TOKEN, REME_DEFAULT_HOST, REME_DEFAULT_PORT
from ..schema.launch import LAUNCH_ENV_FIELDS
from . import WORKER_READY

_RESTART_STARTUP_TIMEOUT = 60


@contextmanager
def _stop_requests(watch_stdin: bool):
    """Latch signals and owner EOF on the same selectable socket, including during a restart."""
    reader, writer = socket.socketpair()

    def stop(*_):
        writer.close()

    def watch_owner(stdin: int):
        try:
            while os.read(stdin, 4096):
                pass
        finally:
            stop()

    with reader, writer:
        previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            if watch_stdin:
                threading.Thread(target=watch_owner, args=(sys.stdin.fileno(),), daemon=True).start()
            yield reader
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def _kill_tree(process: psutil.Process) -> None:
    with suppress(psutil.NoSuchProcess):
        # Freeze each parent before enumerating its children, including detached process groups.
        process.suspend()
        try:
            for child in process.children():
                _kill_tree(child)
        finally:
            process.kill()


def _wait_for_worker(process: subprocess.Popen, timeout: float) -> int:
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(
            f"ReMe worker {process.pid} exceeded its {timeout:g}s shutdown deadline. Killing its process tree.",
            file=sys.stderr,
            flush=True,
        )
        with suppress(psutil.NoSuchProcess):
            _kill_tree(psutil.Process(process.pid))
        process.wait()
        return 1


def _handoff(channel: socket.socket, stop: socket.socket, timeout: float | None) -> tuple[bool, bytes]:
    """A worker must finish startup before it can propose another replacement."""
    deadline = None if timeout is None else time.monotonic() + timeout
    started = False
    message = bytearray()
    while True:
        # Windows console signals are dispatched by Python when select returns.
        poll = 0.25 if os.name == "nt" else None
        if not started and deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            poll = min(poll, remaining) if poll is not None else remaining
        ready, _, _ = select.select([stop, channel], [], [], poll)
        if stop in ready:
            return started, b""
        if channel in ready:
            try:
                part = channel.recv(65536 if started else 1)
            except ConnectionResetError:
                return started, b""
            if not part:
                return started, bytes(message)
            if not started:
                if part != WORKER_READY:
                    raise ValueError("Invalid worker readiness signal")
                started = True
            else:
                message.extend(part)


def _run_worker(stop, worker, connection, inputs, environment, *, start_new_session, startup_timeout):
    """Return only after reaping this worker, even if startup or the private channel fails."""
    service = connection["service"]
    host = service.get("host") or REME_DEFAULT_HOST
    port = service.get("port") or REME_DEFAULT_PORT
    # Only public names belong on argv. Keep the full launch config on stdin.
    command = [sys.executable, *worker, str(host), str(port), *connection["plugins"]]
    if service.get("mcp_path", DEFAULT_MCP_PATH) != DEFAULT_MCP_PATH:
        command.append(f"--mcp-path={service['mcp_path']}")
    parent, child = socket.socketpair()
    with parent, child:
        options = {} if os.name == "nt" else {"pass_fds": (child.fileno(),), "start_new_session": start_new_session}
        with subprocess.Popen(command, stdin=subprocess.PIPE, env=environment, **options) as process:
            try:
                descriptor = child.share(process.pid).hex() if os.name == "nt" else child.fileno()
                child.close()
                with process.stdin as stream:
                    stream.write(json.dumps({**inputs, "socket": descriptor}).encode())
                started, message = _handoff(parent, stop, startup_timeout)
            finally:
                parent.close()
                # Leave the parent process's watchdog time to reap the supervisor.
                status = _wait_for_worker(process, timeout=8)
    return started, message, status if status >= 0 else 128 - status


def run_supervised(
    arguments: dict,
    connection: dict,
    inherited: dict,
    dotenv: dict,
    *,
    worker=("-m", "reme.daemon.worker"),
    exit_on_stdin_eof: bool = False,
) -> None:
    """Keep the last healthy launch until its replacement is ready. Recover at most once."""
    baseline = {**dotenv, **inherited}
    token = baseline.pop(REME_API_TOKEN, "").strip()
    dotenv = {key: value for key, value in dotenv.items() if key != REME_API_TOKEN}
    sources = {key: "system" if key in inherited else "dotenv" for key in LAUNCH_ENV_FIELDS if key in baseline}
    inputs = {
        "token": token,
        "baseline": {key: baseline[key] for key in sources},
        "sources": sources,
        "dotenv": list(dotenv),
    }
    run_id = None
    launch = {"cli_args": arguments, "env": {}}
    # Keep the resolved input private. Reopening the same filename on recovery
    # could send the old listener to a different workspace.
    config = resolve_app_config(log_config=False, _environment=baseline, **arguments)
    previous = None
    phase = "startup"
    with _stop_requests(exit_on_stdin_eof) as stop:
        while not select.select([stop], [], [], 0)[0]:
            try:
                started, message, status = _run_worker(
                    stop,
                    worker,
                    connection,
                    {**inputs, "launch": launch, "config": config, "run_id": run_id},
                    {**baseline, **launch["env"]},
                    start_new_session=not exit_on_stdin_eof,
                    startup_timeout=None if phase == "startup" else _RESTART_STARTUP_TIMEOUT,
                )
                failure = f"exit {status}"
            except (OSError, ValueError) as exc:
                # Spawn errors can contain the environment or arguments.
                started, message, status = False, b"", 1
                failure = type(exc).__name__
            if select.select([stop], [], [], 0)[0]:
                return
            if not started:
                print(f"ReMe worker {phase} failed ({failure}).", file=sys.stderr, flush=True)
                if previous is None:
                    raise SystemExit(status or 1)
                launch, connection, config = previous
                previous = None
                phase = "recovery"
                run_id = None  # A restored worker has its own identity.
                continue
            if status:
                raise SystemExit(status)
            if not message:
                return
            previous = launch, connection, config
            phase = "replacement"
            launch, connection, run_id = json.loads(message)
            config = connection.pop("config")
