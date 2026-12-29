"""Run each CLI and daemon in the same temporary workspace."""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import reme_app
import yaml


def app_command(root=Path(__file__).parent, entrypoint="from sample_app import Sample; Sample.cli()"):
    # Wheel tests must import the installed package, never a sibling source checkout.
    paths = os.pathsep.join([str(root), str(Path(reme_app.__file__).parents[1])])
    env = dict(os.environ, PYTHONPATH=paths)
    for key in ("SAMPLE_TOKEN", "SAMPLE_SERVICE_TOKEN"):
        env.pop(key, None)
    # Simulate an interactive CLI even when a background test runner ignores Ctrl+C.
    setup = "import signal\nsignal.signal(signal.SIGINT, signal.default_int_handler)\n"
    return [sys.executable, "-c", setup + entrypoint], env


@pytest.fixture
def sample_cli():
    return app_command()


@pytest.fixture
def wait_until():
    def poll(check, process=None):
        until = time.monotonic() + 30
        while time.monotonic() < until:
            if process is not None:
                assert process.poll() is None, "daemon exited unexpectedly"
            try:
                if value := check():
                    return value
            except httpx.TransportError:
                pass
            time.sleep(0.1)
        raise AssertionError("timed out waiting for " + check.__name__)

    return poll


@pytest.fixture
def serve(tmp_path, unused_tcp_port, wait_until):
    @contextmanager
    def start(*application, token=None, start_args=(), **config):
        url = f"http://127.0.0.1:{unused_tcp_port}"
        command, env = app_command(*application)
        env["SAMPLE_URL"] = url
        headers = {}
        if token:
            env[config.get("service", {}).get("token_env", "SAMPLE_TOKEN")] = token
            headers["Authorization"] = f"Bearer {token}"
        config.setdefault("service", {})["port"] = unused_tcp_port
        (tmp_path / "app.yaml").write_text(yaml.safe_dump(config))

        def cli(*args):
            args = list(args)
            if args[0] in {"run", "task"}:
                args.insert(1, "config=app.yaml")
            if args[0] == "daemon":
                args.append("config=app.yaml")
            elif args[0] != "task":
                args.append("--json")
            output = subprocess.check_output([*command, *args], env=env, cwd=tmp_path, timeout=15)
            return json.loads(output)

        def wait_for(check):
            return wait_until(check, process)

        process = subprocess.Popen([*command, "start", "config=app.yaml", *start_args], env=env, cwd=tmp_path)
        try:
            with httpx.Client(base_url=url, headers=headers, trust_env=False) as http:
                wait_for(lambda: http.post("/jobs/health_check").json()["answer"]["ready"])
                yield http, cli, wait_for
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=20)

    return start
