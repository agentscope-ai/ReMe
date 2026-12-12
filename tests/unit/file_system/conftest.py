import pytest
import pytest_asyncio

from reme.components.file_system import CallScope
from tests.unit.file_system_support import open_filesystem
from reme.core.context import ApplicationContext
from reme.schema.shell import ShellRequest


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


@pytest.fixture
def run(filesystem, scope):
    async def invoke(cmd, *, status=0, allowed=scope):
        result = await filesystem.shell(ShellRequest(cmd=cmd), scope=allowed)
        assert result.exit_code == status, (cmd, result)
        assert filesystem.engine.native.active_streams == filesystem.engine.native.allocated_bytes == 0
        return result

    return invoke
