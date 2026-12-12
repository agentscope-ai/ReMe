"""Run hosted ReMe on local disk and manage its independent snapshot writer."""

from contextlib import contextmanager, suppress
from functools import partial
import logging
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event, Thread

if __package__:
    from .workspace_snapshots import CODEX_HOME, WorkspaceSnapshots, recovery_plan, restored_threads, run_writer
else:
    from workspace_snapshots import CODEX_HOME, WorkspaceSnapshots, recovery_plan, restored_threads, run_writer


WORKSPACE = Path("/tmp/reme-runtime/workspace")
_LOGGER = logging.getLogger(__name__)


def _codex_server(config):
    """Keep Codex's runtime files under the fixed local workspace."""
    names = {
        getattr(wrapper, "app_server", "default")
        for wrapper in config.components.get("agent_wrapper", {}).values()
        if wrapper.backend == "codex"
    }
    if not names:
        return None
    if len(names) != 1:
        raise ValueError("Hosted workspaces require one SDK server for its Codex wrappers")
    (name,) = names
    server = config.components.get("codex_app_server", {}).get(name)
    if server is None or server.backend != "sdk" or getattr(server, "codex_home", CODEX_HOME) != CODEX_HOME:
        raise ValueError("Hosted workspaces require the Codex SDK with codex_home=.codex")
    return name


def configure_recovery(app, workspace):
    """Schedule only local Codex index reconstruction, when cold restore produced a plan."""
    if not recovery_plan(workspace).is_file():
        return None
    from reme.components.agent.codex_app_server import SdkCodexAppServer

    servers = app.context.components.get("codex_app_server", {})
    server = servers.get(_codex_server(app.config) or "default")
    if isinstance(server, SdkCodexAppServer) and server.session_path == workspace / CODEX_HOME:
        server.rebuild_history_on_start(restored_threads(workspace))
        return partial(recovery_plan(workspace).unlink, missing_ok=True)
    return None


def validate_workspace(config, workspace):
    """Bind the service and native history to the workspace the writer owns."""
    if Path(config.workspace_dir) != workspace or any(
        not path.resolve().is_relative_to(workspace) for path in config.workspace_directories
    ):
        raise ValueError("The Space manages its local workspace path")
    _codex_server(config)


def restore_workspace(workspace, storage):
    """Recover a cold workspace without overwriting a live local directory."""
    WorkspaceSnapshots(workspace, storage).restore()


def serve_writer(workspace, storage):
    """Run the backup child, including its final synchronization on normal stop."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    run_writer(workspace, storage, stop)


@contextmanager
def supervise_backup(entry):
    """Keep the backup process alive across HTTP worker restarts."""
    stop = Event()
    command = [sys.executable, str(entry), "--workspace-writer"]

    def watch():
        while not stop.is_set():
            try:
                # Popen's context manager waits without a shutdown timeout.
                process = subprocess.Popen(  # pylint: disable=consider-using-with
                    command,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError as exc:
                _LOGGER.warning("Cannot launch Hosted workspace sync: %s", exc)
            else:
                while not stop.wait(0.25) and process.poll() is None:
                    pass
                if stop.is_set():
                    with suppress(ProcessLookupError):
                        process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            process.kill()
                        with suppress(subprocess.TimeoutExpired):
                            process.wait(timeout=1)
                    return
                _LOGGER.warning("Hosted workspace sync exited with status %s", process.returncode)
            stop.wait(2)

    monitor = Thread(target=watch, name="workspace-sync", daemon=True)
    monitor.start()
    try:
        yield
    finally:
        stop.set()
        monitor.join(timeout=5)
