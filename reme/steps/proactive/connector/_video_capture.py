"""FFmpeg windowing, decoding and cleanup shared by continuous video collectors."""

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
import os
from pathlib import Path
import re
from stat import S_ISREG
import tempfile
import time
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from ....utils.async_utils import finish_cleanup
from ....utils.files.file_sync import sync_file
from ....utils.local_backend import LocalProcessBackend

MAX_FRAME_BYTES = 5 * 1024 * 1024
_IMAGE_INPUT_PIXELS = 40_000_000
_MAX_MEDIA_BYTES = 128 * 1024 * 1024
_PTS = re.compile(r"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:\s*(-?[0-9.eE+]+)")


@contextmanager
def open_media(path: Path, flags=os.O_RDONLY):
    """Only open regular media files, even if a staged or archived path was replaced."""
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        if not S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("Captured media must be a regular file")
        yield handle


def _sync_frame(path: Path, byte_limit: int) -> int:
    """Validate the complete staged PNG before making it durable."""
    from PIL import Image

    with open_media(path, os.O_RDWR) as handle:
        size = os.fstat(handle.fileno()).st_size
        if size > byte_limit:
            raise ValueError("Video frame exceeds max_frame_bytes")
        with Image.open(handle, formats=["PNG"]) as image:
            if image.width * image.height > _IMAGE_INPUT_PIXELS:
                raise ValueError("Video frame exceeds the pixel limit")
            image.verify()
        sync_file(handle.fileno())
    return size


class VideoCaptureOptions(BaseModel):
    """FFmpeg limits and sampling parameters for one continuous input."""

    model_config = ConfigDict(allow_inf_nan=False, strict=True, hide_input_in_errors=True)

    input_formats: ClassVar[tuple[str, ...]] = ()
    sample_fps: float = Field(default=0.1, gt=0, le=60)
    segment_seconds: float = Field(default=120, gt=0, le=300)
    max_pending_segments: int = Field(default=2, ge=1, le=20)
    max_frame_bytes: int = Field(default=MAX_FRAME_BYTES, gt=0)
    read_timeout_seconds: float = Field(default=20, gt=0)
    ffmpeg: str = Field(default="ffmpeg", min_length=1)

    def input_stream_args(self):
        """Return the input selector and stream mapping for FFmpeg."""
        raise NotImplementedError


class MediaCaptureError(RuntimeError):
    """A capture or decoding failure."""


class MediaDisconnectedError(MediaCaptureError):
    """A continuous media source ended before its owner asked it to stop."""


class MediaReadTimeout(TimeoutError):
    """A media deadline, distinct from ASR provider or other processing timeouts."""


@dataclass(frozen=True)
class CapturedWindow:
    """Staged evidence and timestamps from one closed media window, ready to commit."""

    directory: Path
    offsets_ms: list[int]
    start_seconds: float
    end_seconds: float
    captured_at: datetime

    @property
    def started_at(self):
        """Derive wall time from the media interval FFmpeg closed."""
        return self.captured_at - timedelta(
            milliseconds=round(self.end_seconds * 1000) - round(self.start_seconds * 1000),
        )

    def frame_entries(self, files, byte_limit):
        """Describe checked frames in capture order with offsets and wall times."""
        frames = files.checked(self.directory / "frames")
        images = sorted(frames.glob("*.png"))
        if not images or len(images) != len(self.offsets_ms):
            raise MediaCaptureError("Captured window has invalid sampled frame count or timestamps")
        total = 0
        for image, offset in zip(images, self.offsets_ms):
            total += _sync_frame(files.checked(image), min(byte_limit, MAX_FRAME_BYTES))
            if total > _MAX_MEDIA_BYTES:
                raise ValueError("Decoded video window exceeds byte limit")
            yield {
                "path": f"frames/{image.name}",
                "offset_ms": offset,
                "captured_at": self.started_at + timedelta(milliseconds=offset),
            }


def _closed_window(line, path):
    """FFmpeg emits the expected local filename and its media interval after closing it."""
    try:
        name, start, end = line.decode("ascii").split(",")
        start, end = float(start), float(end)
    except ValueError:
        raise MediaCaptureError("Invalid media segment index") from None
    if not line.endswith(b"\n") or name != path.name:
        raise MediaCaptureError("Invalid or nonsequential media segment filename")
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise MediaCaptureError("Invalid media segment interval")
    if path.stat().st_size > _MAX_MEDIA_BYTES:
        raise MediaCaptureError("Live-media window byte limit exceeded")
    return path, start, end, datetime.now(timezone.utc)


async def _discard(reader):
    while await reader.read(65536):
        pass


async def _watch_input(reader, state):
    """Keep only container and HTTP status codes, discarding addresses and request headers."""
    fragment = ""
    while chunk := await reader.read(65536):
        fragment = (fragment + chunk.decode(errors="replace"))[-16384:]
        match = re.search(r"Input #0, ([A-Za-z0-9_]+)", fragment)
        if match:
            state["format"] = match.group(1)
        match = re.search(r"HTTP error ([0-9]{3})\b", fragment)
        if match:
            state["http_status"] = match.group(1)


async def _decode_window(runner, options, path, output, start, end, captured_at):
    """Decode a closed container into the staging directory on the resource filesystem."""
    frames = output / "frames"
    frames.mkdir(parents=True)
    timeout = max(30, options.read_timeout_seconds + options.segment_seconds)

    async def decode(stream, filters, *output_args):
        command = [options.ffmpeg, "-nostdin", "-hide_banner", "-copyts", "-i", str(path)]
        command.extend(["-map", f"0:{stream}:0", f"-filter:{stream}", filters, *output_args])
        result = await runner.exec_shell(command, timeout=timeout, raise_errors=True)
        if result.exit_code:
            raise MediaCaptureError(f"Cannot decode captured media stream {stream}")
        return result.stderr.decode(errors="replace")

    sample = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{1 / options.sample_fps})',showinfo"
    diagnostics = await decode("v", sample, "-fps_mode", "vfr", str(frames / "%06d.png"))
    offsets = []
    duration_ms = round(end * 1000) - round(start * 1000)
    for timestamp in _PTS.findall(diagnostics):
        position = float(timestamp)
        offset = round((position - start) * 1000)
        # Container time bases may round a boundary by a fraction of one millisecond.
        if offset < -1 or offset > duration_ms:
            raise MediaCaptureError("Sampled frame lies outside its media window")
        offset = max(0, offset)
        if offsets and offset <= offsets[-1]:
            raise MediaCaptureError("Sampled frame timestamps must increase")
        offsets.append(offset)
    if re.search(r"Stream #0:\d+[^\n]*Audio:", diagnostics):
        duration = end - start
        audio = output / "audio.wav"
        align = (
            f"atrim=start={start}:end={end},asetpts=PTS-{start}/TB,"
            f"aresample=16000:async=1:first_pts=0,apad=whole_dur={duration},atrim=duration={duration}"
        )
        await decode("a", align, "-loglevel", "error", "-ac", "1", "-c:a", "pcm_s16le", str(audio))
        if not audio.is_file():
            raise MediaCaptureError("Cannot decode captured audio window")
    return CapturedWindow(output, offsets, start, end, captured_at)


async def capture_windows(*, options: VideoCaptureOptions, directory: Path):
    """Decode closed windows while an independent producer bounds and reaps the input."""
    runner = LocalProcessBackend()
    # Reserve one slot for completion, even when the consumer is busy committing a window.
    queue = asyncio.Queue(maxsize=options.max_pending_segments + 1)
    with (
        tempfile.TemporaryDirectory(prefix="reme-live-media-") as temporary,
        tempfile.TemporaryDirectory(prefix=".capture-", dir=directory) as staging,
    ):
        root = Path(temporary)
        command = [
            options.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-copyts",
            "-start_at_zero",
            *options.input_stream_args(),
            "-f",
            "segment",
            "-segment_format",
            "matroska",
            "-segment_time",
            str(options.segment_seconds),
            "-reset_timestamps",
            "0",
            "-segment_list",
            "pipe:1",
            "-segment_list_type",
            "csv",
            str(root / "window-%08d.mkv"),
        ]

        async def produce():
            process = await runner._start_process(  # pylint: disable=protected-access
                command,
                str(root),
                stdin=asyncio.subprocess.DEVNULL,
            )
            input_state = {}
            diagnostics = asyncio.create_task(_watch_input(process.stderr, input_state))
            number = 0
            last_size = 0
            active_at = time.monotonic()
            window_at = active_at
            try:
                while True:
                    path = root / f"window-{number:08d}.mkv"
                    try:
                        line = await asyncio.wait_for(process.stdout.readline(), min(1, options.read_timeout_seconds))
                    except TimeoutError:
                        line = None
                    if options.input_formats and input_state.get("format") not in (None, *options.input_formats):
                        raise MediaCaptureError("Unsupported live-media container; use HLS/HTTP-FLV")
                    if line is None:
                        # The open window can grow between close notifications, even without a keyframe.
                        size = path.stat().st_size if path.exists() else 0
                        if size > _MAX_MEDIA_BYTES:
                            raise MediaCaptureError("Live-media window byte limit exceeded")
                        now = time.monotonic()
                        if size != last_size:
                            last_size, active_at = size, now
                        if now - active_at > options.read_timeout_seconds:
                            raise MediaReadTimeout("Live-media input stopped producing data")
                        if now - window_at > options.segment_seconds * 4 + options.read_timeout_seconds:
                            raise MediaReadTimeout("Live-media input did not close a bounded window")
                        continue
                    if not line:
                        try:
                            ended = asyncio.gather(process.wait(), asyncio.shield(diagnostics))
                            code, _ = await asyncio.wait_for(ended, options.read_timeout_seconds)
                        except TimeoutError:
                            raise MediaReadTimeout("Live-media input did not finish after closing its index") from None
                        if code:
                            status = input_state.get("http_status")
                            detail = f" (HTTP {status})" if status else ""
                            raise MediaDisconnectedError(f"Live-media input exited unsuccessfully{detail}")
                        return
                    if queue.qsize() >= options.max_pending_segments:
                        raise MediaCaptureError("Live-media processing backlog exceeded")
                    queue.put_nowait(_closed_window(line, path))
                    number += 1
                    last_size = 0
                    active_at = window_at = time.monotonic()
            finally:
                if process.returncode is None or not diagnostics.done():
                    communication = asyncio.gather(_discard(process.stdout), diagnostics)
                    terminate = runner._stop_process(process, communication)  # pylint: disable=protected-access
                    await finish_cleanup(asyncio.gather(terminate, process.wait()))

        producer = asyncio.create_task(produce())
        producer.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while (item := await queue.get()) is not None:
                path, start, end, captured_at = item
                stage = Path(staging) / path.stem
                try:
                    window = await _decode_window(runner, options, path, stage, start, end, captured_at)
                except TimeoutError:
                    raise MediaCaptureError("Local media decoding timed out") from None
                finally:
                    path.unlink(missing_ok=True)
                yield window
            await producer
        finally:
            producer.cancel()
            await finish_cleanup(asyncio.gather(producer, return_exceptions=True))
