"""Own a single HTTP child. A private socket carries the next complete launch."""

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

from ..constants import REME_API_TOKEN, REME_DEFAULT_HOST, REME_DEFAULT_PORT
from ..schema.launch import LAUNCH_ENV_FIELDS


@contextmanager
def _channel():
    parent, child = socket.socketpair()
    with parent, child:
        yield parent, child


def _stop(_signum, _frame):
    raise KeyboardInterrupt


def _stdin_closed_socket() -> socket.socket:
    """Signal owner exit on a socket selectable alongside the worker on all platforms."""
    reader, writer = socket.socketpair()
    stdin = sys.stdin.fileno()

    def wait_for_eof():
        with writer:
            while os.read(stdin, 4096):
                pass

    threading.Thread(target=wait_for_eof, daemon=True).start()
    return reader


def _kill_tree(process: psutil.Process) -> None:
    with suppress(psutil.NoSuchProcess):
        # Freeze each parent before enumerating its children, including detached process groups.
        process.suspend()
        try:
            for child in process.children():
                _kill_tree(child)
        finally:
            process.kill()


def _wait_for_worker(process: subprocess.Popen, timeout: float = 10) -> None:
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        with suppress(psutil.NoSuchProcess):
            _kill_tree(psutil.Process(process.pid))
        process.wait()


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
    previous = signal.signal(signal.SIGTERM, _stop)
    owner = _stdin_closed_socket() if exit_on_stdin_eof else None
    try:
        while True:
            if owner is not None and select.select([owner], [], [], 0)[0]:
                return
            environment = {**baseline, **launch["env"]}
            service = connection["service"]
            host = service.get("host") or REME_DEFAULT_HOST
            port = service.get("port") or REME_DEFAULT_PORT
            with _channel() as (parent, child):
                command = [sys.executable, *worker, str(host), str(port), *connection["plugins"]]
                options = {} if os.name == "nt" else {"pass_fds": (child.fileno(),), "start_new_session": owner is None}
                with subprocess.Popen(command, stdin=subprocess.PIPE, env=environment, **options) as process:
                    shutdown_timeout = 10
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
                        if owner is not None and owner in select.select([owner, parent], [], [])[0]:
                            # Closing our control socket asks the HTTP worker to run Application.close().
                            shutdown_timeout = 4.5
                            return
                        with parent.makefile("rb") as reader:
                            message = reader.readline()
                    finally:
                        parent.close()
                        _wait_for_worker(process, timeout=shutdown_timeout)
                if process.returncode and not message:
                    raise SystemExit(process.returncode)
                if not message:
                    return
                launch, connection, run_id = json.loads(message)
    except KeyboardInterrupt:
        return
    finally:
        if owner is not None:
            owner.close()
        signal.signal(signal.SIGTERM, previous)
