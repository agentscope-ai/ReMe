import pytest_asyncio

from reme.components.file_system import CallScope, LocalFileSystem
from reme.core.context import ApplicationContext


@pytest_asyncio.fixture
async def filesystem(tmp_path):
    for name in ("daily", "digest", "resource", "project"):
        (tmp_path / name).mkdir()
    fs = LocalFileSystem(app_context=ApplicationContext(workspace_dir=str(tmp_path)), python={"enabled": True})
    async with fs:
        yield fs


@pytest_asyncio.fixture
async def scope():
    return CallScope.from_config(
        read_paths=["daily", "digest", "resource", "project"], write_paths=["daily", "digest", "project"]
    )
