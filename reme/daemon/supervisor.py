"""Own one HTTP worker at a time and reap it before exiting or replacing it."""

import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager, suppress

import psutil

from ..constants import DEFAULT_MCP_PATH, REME_API_TOKEN, REME_DEFAULT_HOST, REME_DEFAULT_PORT
from ..schema import ServiceConfig
from ..schema.launch import LAUNCH_ENV_FIELDS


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


def _handoff(channel: socket.socket, stop: socket.socket) -> bytes:
    """Receive a complete restart request or stop as soon as the owner goes away."""
    message = bytearray()
    # Windows console signals are dispatched by Python when select returns.
    poll = 0.25 if os.name == "nt" else None
    while True:
        ready, _, _ = select.select([stop, channel], [], [], poll)
        if stop in ready:
            return b""
        if channel in ready:
            part = channel.recv(65536)
            if not part:
                return bytes(message)
            message.extend(part)


def run_supervised(
    arguments: dict,
    connection: dict,
    inherited: dict,
    dotenv: dict,
    *,
    worker=("-m", "reme.daemon.worker"),
    exit_on_stdin_eof: bool = False,
) -> None:
    """Capture the initial environment once and replace the child only on request."""
    baseline = {**dotenv, **inherited}
    token = baseline.pop(REME_API_TOKEN, "").strip()
    dotenv = {key: value for key, value in dotenv.items() if key != REME_API_TOKEN}
    sources = {key: "system" if key in inherited else "dotenv" for key in LAUNCH_ENV_FIELDS if key in baseline}
    run_id = None
    launch = {"cli_args": arguments, "env": {}}
    with _stop_requests(exit_on_stdin_eof) as stop:
        while not select.select([stop], [], [], 0)[0]:
            service = connection["service"]
            host = service.get("host") or REME_DEFAULT_HOST
            port = service.get("port") or REME_DEFAULT_PORT
            # Only public names belong on argv. Keep the full launch config on stdin.
            aliases = ServiceConfig.model_validate(service).cli_aliases
            parent, child = socket.socketpair()
            with parent, child:
                command = [sys.executable, *worker, str(host), str(port), *connection["plugins"]]
                command.extend(f"{alias}={job}" for alias, job in aliases.items())
                if service.get("mcp_path", DEFAULT_MCP_PATH) != DEFAULT_MCP_PATH:
                    command.append(f"--mcp-path={service['mcp_path']}")
                options = (
                    {}
                    if os.name == "nt"
                    else {"pass_fds": (child.fileno(),), "start_new_session": not exit_on_stdin_eof}
                )
                with subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    env={**baseline, **launch["env"]},
                    **options,
                ) as process:
                    try:
                        descriptor = child.share(process.pid).hex() if os.name == "nt" else child.fileno()
                        child.close()
                        with process.stdin as stream:
                            stream.write(
                                json.dumps(
                                    {
                                        "socket": descriptor,
                                        "launch": launch,
                                        "token": token,
                                        "run_id": run_id,
                                        "baseline": {key: baseline[key] for key in sources},
                                        "sources": sources,
                                        "dotenv": list(dotenv),
                                    },
                                ).encode(),
                            )
                        message = _handoff(parent, stop)
                    finally:
                        parent.close()
                        # Leave the parent process's watchdog time to reap the supervisor.
                        status = _wait_for_worker(process, timeout=8)
                if status:
                    raise SystemExit(status if status > 0 else 128 - status)
                if not message:
                    return
                launch, connection, run_id = json.loads(message)
