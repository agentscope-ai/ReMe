"""Exercise camera framing and shutdown with a simulated FFmpeg pipe."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from reme_auto_video.camera import media


@pytest.mark.asyncio
async def test_camera_batches_and_cancels_during_read(monkeypatch):
    process = Mock(stdout=asyncio.StreamReader(), returncode=None, communicate=AsyncMock())
    launch = AsyncMock(return_value=process)
    monkeypatch.setattr(media, "sys", Mock(platform="darwin"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)

    # Synthetic chunks with deliberately identical samples across batches.
    sample = b"\xff\xd8synthetic\xff\xd9"
    process.stdout.feed_data(sample * 4)
    stream = media.capture(ffmpeg="mock-ffmpeg", frame_interval_seconds=5, frames_per_batch=2)
    for _ in range(2):
        start, end, frames, audio = await anext(stream)
        assert frames == [(start, sample), (end, sample)]
        assert start.tzinfo and end.tzinfo and audio is None
    launch.assert_awaited_once()
    assert "default:none" in launch.call_args.args and "-an" in launch.call_args.args
    pending = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    process.kill.assert_called_once()
    process.communicate.assert_awaited_once()
