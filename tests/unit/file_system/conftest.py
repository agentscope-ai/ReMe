import pytest_asyncio

from reme.components.file_system import CallScope
from tests.unit.file_system_support import open_filesystem
from reme.core.context import ApplicationContext


@pytest_asyncio.fixture
async def filesystem(tmp_path):
    for name in ("daily", "digest", "resource", "project"):
        (tmp_path / name).mkdir()
    fs = open_filesystem(
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
    )
    async with fs as instance:
        yield instance


@pytest_asyncio.fixture
async def scope():
    return CallScope.from_config(
        read_paths=[
            "remefs://daily",
            "remefs://digest",
            "remefs://resource",
            "remefs://project",
        ],
        write_paths=["remefs://daily", "remefs://digest", "remefs://project"],
    )
