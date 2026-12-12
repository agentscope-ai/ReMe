"""Verify the subprocess used by the service test harness."""

import asyncio
import sys
from . import service_test_support


def test_mock_reme_server_uses_reme_entrypoint(monkeypatch):
    """The test server helper should spawn the reme CLI module, not legacy reme."""
    captured: dict[str, list[str]] = {}

    class DummyProcess:
        """Process stub returned by the patched Popen."""

        stdout = None

        def poll(self):
            """Return a successful process status."""
            return 0

    def fake_popen(cmd, **_kwargs):
        """Capture the spawned command."""
        captured["cmd"] = cmd
        return DummyProcess()

    async def fake_wait_ready(_host, _port, _timeout):
        return None

    monkeypatch.setattr(service_test_support.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(service_test_support, "_wait_reme_ready", fake_wait_ready)

    async def run():
        async with service_test_support.mock_reme_server(port=45678, log_to_file=False, enable_logo=False):
            pass

    asyncio.run(run())

    assert captured["cmd"][:4] == [sys.executable, "-m", "reme.reme", "start"]
