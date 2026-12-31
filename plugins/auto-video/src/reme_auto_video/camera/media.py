"""Sample the default macOS video device without opening a microphone."""

import asyncio
import sys
from contextlib import suppress
from datetime import UTC, datetime


async def capture(*, ffmpeg: str, frame_interval_seconds: int, frames_per_batch: int):
    """Keep one capture process open across batches and release it on cancellation."""
    if sys.platform != "darwin":
        raise RuntimeError("Camera capture requires macOS and FFmpeg with AVFoundation")

    filters = (
        f"fps=1/{frame_interval_seconds},"
        "scale=960:540:force_original_aspect_ratio=decrease,"
        "pad=960:540:(ow-iw)/2:(oh-ih)/2"
    )
    device = ("-f", "avfoundation", "-framerate", "30", "-i", "default:none")
    output = ("-q:v", "3", "-c:v", "mjpeg", "-threads:v", "1", "-f", "image2pipe", "pipe:1")
    process = await asyncio.create_subprocess_exec(
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        *device,
        "-an",
        "-vf",
        filters,
        *output,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        limit=4 * 1024 * 1024,
    )
    try:
        while True:
            frames = []
            for _ in range(frames_per_batch):
                async with asyncio.timeout(frame_interval_seconds + 10):
                    data = await process.stdout.readuntil(b"\xff\xd9")  # End of a JPEG from FFmpeg.
                frames.append((datetime.now(UTC), data))
            yield frames[0][0], frames[-1][0], frames, None
    finally:
        # Drain any buffered output so a full stdout pipe cannot block shutdown.
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        await process.communicate()
