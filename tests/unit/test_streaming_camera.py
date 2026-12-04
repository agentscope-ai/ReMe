"""The camera preset publishes ordinary resources and owns its capture process."""

import asyncio
from datetime import datetime
from unittest.mock import AsyncMock, Mock

from PIL import Image
import pytest

from reme.components.job import BackgroundJob
from reme.components.proactive.connector import ConnectorManager
from reme.core.context import ApplicationContext
from reme.schema.resource_metadata import ResourceMetadata
from reme.steps.proactive.connector import streaming_camera
from reme.steps.proactive.connector.base import update_connector_control
from .proactive_helpers import running_system


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["pause", "stop"])
async def test_camera_rechecks_controls_after_pending_deliveries(tmp_path, monkeypatch, action):
    """A pause or shutdown during delivery must prevent the camera from opening."""
    step = streaming_camera.StreamingCameraStep(
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        connector_job="streaming_camera_loop",
    )
    stop = asyncio.Event()
    load = step.load_control

    async def load_control():
        enabled = await load()
        if not enabled:
            stop.set()
        return enabled

    async def flush(_root):
        if action == "pause":
            await update_connector_control(step, step.connector_job, enabled=False)
        else:
            stop.set()
        return True

    monkeypatch.setattr(step, "load_control", load_control)
    deliveries = AsyncMock(side_effect=flush)
    monkeypatch.setattr(step, "flush_deliveries", deliveries)
    monkeypatch.setattr(streaming_camera, "_camera_input", Mock(side_effect=AssertionError("camera opened")))
    async with asyncio.timeout(5):
        await step(stop_event=stop)
    deliveries.assert_awaited_once()


@pytest.mark.asyncio
async def test_camera_batches_frames_and_reopens_only_after_resume(tmp_path, monkeypatch):
    """Exercise the registered Job and preset controls with a simulated FFmpeg process."""
    started, stopped = asyncio.Queue(), asyncio.Queue()

    async def start(_runner, _command, _cwd, **_kwargs):
        process = Mock(stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(), wait=AsyncMock())
        started.put_nowait(process)
        return process

    def kill(process):
        process.stdout.feed_eof()
        process.stderr.feed_eof()
        stopped.put_nowait(process)

    monkeypatch.setattr(streaming_camera, "_camera_input", lambda: ["-f", "lavfi", "-i", "testsrc"])
    monkeypatch.setattr(streaming_camera.LocalProcessBackend, "_start_process", start)
    monkeypatch.setattr(streaming_camera.LocalProcessBackend, "_kill_process", staticmethod(kill))
    pixels = bytes([41, 51, 61]) * (960 * 540)
    job_name = "streaming_camera_loop"
    source_id = f"preset:{job_name}"
    runtime_name = "proactive_camera"
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": runtime_name}]) as (
        manager,
        context,
        _,
    ):
        connectors = ConnectorManager(app_context=context, agent_manager=manager)
        context.components["connector_manager"] = {"default": connectors}
        job_config = context.app_config.jobs[job_name].model_dump(exclude_unset=True)
        job_config["steps"][0]["frames_per_batch"] = 2
        job = BackgroundJob(name=job_name, app_context=context, **{**job_config, "enabled": True})
        context.jobs[job_name] = job
        await connectors.controls.update(job_name, enabled=False)
        inbox = manager.runtimes[runtime_name].inbox
        async with asyncio.timeout(8), connectors, job:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(started.get(), 0.1)
            assert not (await connectors.status(source_id))["enabled"]
            await connectors.update(source_id, enabled=True)
            first = await started.get()
            first.stdout.feed_data(pixels * 4)
            while len(await inbox.pending_ids()) < 2:
                await asyncio.sleep(0.01)
            assert started.empty()
            for entry in (await inbox.read(state="pending"))["items"]:
                assert entry["source_ref"]["source_id"] == source_id
                manifest, *frames = [tmp_path / path for path in entry["item"]["paths"]]
                metadata = ResourceMetadata.model_validate_json(manifest.read_text())
                assert metadata.source == "streaming_camera" and len(frames) == len(metadata.files) == 2
                for frame, file in zip(frames, metadata.files, strict=True):
                    assert file.path == frame.name
                    assert datetime.fromisoformat(file.captured_at).tzinfo
                    with Image.open(frame) as image:
                        assert image.getpixel((0, 0)) == (41, 51, 61)
            await connectors.update(source_id, enabled=False)
            assert await stopped.get() is first
            await connectors.update(source_id, enabled=True)
            second = await started.get()
        assert stopped.get_nowait() is second
        first.wait.assert_awaited_once()
        second.wait.assert_awaited_once()
