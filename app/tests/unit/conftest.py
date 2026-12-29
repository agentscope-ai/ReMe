"""Shared filesystem and daemon fixtures."""

import pytest


@pytest.fixture
def symlink():
    def create(link, target):
        try:
            link.symlink_to(target)
        except OSError as exc:
            if getattr(exc, "winerror", exc.errno) == 1314:
                pytest.skip("Creating symbolic links requires Windows developer mode or a privilege")
            raise

    return create


@pytest.fixture
def manager(tmp_path, monkeypatch):
    from contextlib import closing

    from reme_app import Application
    from reme_app.daemon.service_manager import ServiceManager
    from reme_app.daemon.storage import Store
    from reme_app.daemon.supervisor import Supervisor
    from reme_app.daemon.task_manager import TaskManager

    monkeypatch.chdir(tmp_path)
    server = Supervisor(Application, {"workspace": {"root": str(tmp_path)}})
    with closing(Store(tmp_path / "state.db")) as store:
        server.store = store
        server.tasks = TaskManager(server)
        server.service = ServiceManager(server)
        yield server.tasks
