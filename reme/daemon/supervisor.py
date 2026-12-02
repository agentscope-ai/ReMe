"""Own a single HTTP child. A private socket carries the next complete launch."""

import json
import os
import signal
import socket
import subprocess
import sys
from contextlib import contextmanager

from ..constants import REME_API_TOKEN, REME_DEFAULT_HOST, REME_DEFAULT_PORT
from ..schema.launch import LAUNCH_ENV_FIELDS


@contextmanager
def _channel():
    parent, child = socket.socketpair()
    with parent, child:
        yield parent, child


def _stop(_signum, _frame):
    raise KeyboardInterrupt


def run_supervised(arguments: dict, connection: dict, inherited: dict, dotenv: dict) -> None:
    """Capture the initial environment once and replace the child only on request."""
    baseline = {**dotenv, **inherited}
    token = baseline.pop(REME_API_TOKEN, "").strip()
    dotenv = {key: value for key, value in dotenv.items() if key != REME_API_TOKEN}
    sources = {key: "system" if key in inherited else "dotenv" for key in LAUNCH_ENV_FIELDS if key in baseline}
    run_id = None
    launch = {"cli_args": arguments, "env": {}}
    previous = signal.signal(signal.SIGTERM, _stop)
    try:
        while True:
            environment = {**baseline, **launch["env"]}
            service = connection["service"]
            host = service.get("host") or REME_DEFAULT_HOST
            port = service.get("port") or REME_DEFAULT_PORT
            with _channel() as (parent, child):
                command = [sys.executable, "-m", "reme.daemon.worker", str(host), str(port), *connection["plugins"]]
                options = {} if os.name == "nt" else {"pass_fds": (child.fileno(),), "start_new_session": True}
                with subprocess.Popen(command, stdin=subprocess.PIPE, env=environment, **options) as process:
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
                        with parent.makefile("rb") as reader:
                            message = reader.readline()
                    finally:
                        parent.close()
                        if process.poll() is None:
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
                if process.returncode and not message:
                    raise SystemExit(process.returncode)
                if not message:
                    return
                launch, connection, run_id = json.loads(message)
    except KeyboardInterrupt:
        return
    finally:
        signal.signal(signal.SIGTERM, previous)
