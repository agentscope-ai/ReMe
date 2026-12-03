"""Capture a configured live stream and publish its media windows to a proactive task."""

import asyncio
from contextlib import aclosing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
import math
import os
from pathlib import Path
import re
from stat import S_ISREG
import tempfile
import time
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4
import wave

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, HttpUrl

from .base import BaseConnectorStep, ResourceDeliveryError
from ...base_step import Ref
from ....components.asr import BaseASR
from ....components.proactive.connector import ConnectorManager
from ....core.registry import R
from ....enumeration import ComponentEnum
from ....utils.proactive_overview import notify_overview
from ....schema import ResourceMetadata
from ....schema.proactive_trace import SourceRef
from ....schema.resource_metadata import RESOURCE_METADATA_FILENAME
from ....schema.speech import ASRResult
from ....utils.async_utils import complete_in_thread, finish_cleanup
from ....utils.files.file_sync import sync_directory, sync_file
from ....utils.files.workspace_files import WorkspaceFiles
from ....utils.local_backend import LocalProcessBackend

MAX_FRAME_BYTES = 5 * 1024 * 1024
_IMAGE_INPUT_PIXELS = 40_000_000
MAX_AUDIO_BYTES = 16 * 1024 * 1024
_MAX_MEDIA_BYTES = 128 * 1024 * 1024
_PTS = re.compile(r"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:\s*(-?[0-9.eE+]+)")
_FINITE_DURATION = re.compile(r"^  Duration: \d+:", re.MULTILINE)


DEFAULT_AUDIO_BYTES = 10 * 1024 * 1024
_ASR_MAX_SECONDS = 150
_PENDING_MANIFEST = ".pending.json"
_MAX_RECONNECT_ATTEMPTS = 3
_BILIBILI_API = "https://api.live.bilibili.com/xlive/web-room/v2/index/getRoomPlayInfo"


LiveSourceId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
LiveSegmentId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
HeaderName = Annotated[str, Field(pattern=r"\A[!#$%&'*+.^_`|~0-9A-Za-z-]+\z")]
HeaderValue = Annotated[str, Field(pattern=r"\A[^\r\n\x00]*\z")]


class StreamingLiveFrame(BaseModel):
    """A PNG with an offset from its media window's start."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    id: str = Field(pattern=r"^[0-9]{6}$")
    path: str
    offset_ms: int = Field(ge=0, strict=True)
    captured_at: AwareDatetime


class StreamingLiveAudio(BaseModel):
    """The complete normalized WAV submitted to ASR, relative to one media window."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    path: Literal["audio.wav"] = "audio.wav"
    sample_rate: Literal[16000] = 16000
    channels: Literal[1] = 1
    encoding: Literal["pcm_s16le"] = "pcm_s16le"
    start_offset_ms: int = Field(default=0, ge=0, strict=True)
    end_offset_ms: int = Field(gt=0, strict=True)


class StreamingLiveCue(BaseModel):
    """A provider-timed speech interval, in milliseconds from the saved WAV's start."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start_ms: int = Field(ge=0, strict=True)
    end_ms: int = Field(gt=0, strict=True)
    text: str = Field(min_length=1)


class StreamingLiveTranscript(ASRResult):
    """A completed ASR outcome, with provider alignment retained without inventing timestamps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["transcribed", "no_speech", "no_audio", "disabled", "failed"]
    text: str = ""
    model: str = ""
    cues: list[StreamingLiveCue] = Field(default_factory=list)


class StreamingLiveSegment(BaseModel):
    """One immutable, ordered group published as one Proactive observation."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal[2] = 2
    source_id: LiveSourceId
    segment_id: LiveSegmentId
    capture_session_id: LiveSegmentId
    started_at: AwareDatetime
    ended_at: AwareDatetime
    sample_fps: float = Field(gt=0)
    frames: list[StreamingLiveFrame] = Field(min_length=1)
    media_start_ms: int = Field(ge=0, strict=True)
    media_end_ms: int = Field(gt=0, strict=True)
    audio: StreamingLiveAudio | None = None
    transcript_path: Literal["transcript.json"] = "transcript.json"

    @property
    def payload_paths(self) -> tuple[str, ...]:
        """Return the complete resource evidence in publication order."""
        paths = ["segment.json", *(frame.path for frame in self.frames)]
        if self.audio is not None:
            paths.append(self.audio.path)
        paths.append(self.transcript_path)
        return tuple(paths)


def validate_uri(uri):
    """Accept HTTP media and supported room pages without credentials in the authority."""
    if not isinstance(uri, str) or not uri or any(character in uri for character in ("\r", "\n", "\0")):
        raise ValueError("media URI must be a non-empty HTTP(S) address")
    parsed = urlsplit(uri)
    if parsed.scheme not in {"http", "https"}:
        raise NotImplementedError("StreamingLive supports HLS/HTTP-FLV over HTTP(S)")
    if not parsed.hostname or parsed.fragment or parsed.username is not None or parsed.password is not None:
        raise ValueError("media URI requires a hostname and no fragment or userinfo")
    if parsed.port == 0:
        raise ValueError("media URI port must be positive")
    return parsed


def bilibili_room_url(url: HttpUrl) -> HttpUrl | None:
    """Normalize room and share links to the same subscription identity."""
    room = re.fullmatch(r"https?://live\.bilibili\.com/(?:blanc/)?([1-9][0-9]*)/?(?:[?#].*)?", str(url))
    return HttpUrl(f"https://live.bilibili.com/{room[1]}") if room else None


class SourceResolutionError(RuntimeError):
    """A supported live source could not supply a usable playback address."""


async def resolve_source(options: "_CaptureOptions"):
    """Resolve a supported room on every connection; direct media uses the supplied address."""
    parsed = validate_uri(options.uri)
    if parsed.hostname != "live.bilibili.com":
        return options
    page = bilibili_room_url(HttpUrl(options.uri))
    if page is None:
        raise ValueError("Bilibili live sources require a numeric room page")
    request_headers = {"User-Agent": "Mozilla/5.0", "Referer": str(page), **(options.headers or {})}
    parameters = {
        "room_id": page.path.strip("/"),
        "no_playurl": 0,
        "mask": 1,
        "qn": 0,
        "platform": "web",
        "protocol": "0,1",
        "format": "0,1,2",
        "codec": "0,1,2",
        "dolby": 5,
        "panorama": 1,
    }
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            response = await client.get(_BILIBILI_API, params=parameters, headers=request_headers)
            response.raise_for_status()
            result = response.json()
    except (httpx.HTTPError, ValueError):
        raise SourceResolutionError("Live-room media resolution failed") from None
    if not isinstance(result, dict) or result.get("code") != 0:
        raise SourceResolutionError("Live-room media resolution was rejected")
    data = result.get("data") or {}
    if data.get("live_status") in (0, 2):
        raise SourceResolutionError("Live room is not broadcasting")
    play = data.get("playurl_info") or {}
    streams = (play.get("playurl") or {}).get("stream") or []
    priorities = {("http_hls", "ts"): 0, ("http_hls", "fmp4"): 1, ("http_stream", "flv"): 2}
    candidates = {}
    for stream in streams:
        for format_info in stream.get("format", []):
            priority = priorities.get((stream.get("protocol_name"), format_info.get("format_name")))
            if priority is None:
                continue
            for codec in format_info.get("codec", []):
                if codec.get("codec_name") != "avc":
                    continue
                for server in codec.get("url_info", []):
                    address = server.get("host", "") + codec.get("base_url", "") + server.get("extra", "")
                    try:
                        validate_uri(address)
                    except (ValueError, NotImplementedError):
                        continue
                    candidates.setdefault(priority, address)
    if not candidates:
        raise SourceResolutionError("Live room supplied no supported HLS/FLV AVC media")
    return options.model_copy(update={"uri": candidates[min(candidates)], "headers": request_headers})


@contextmanager
def _open_media(path: Path, flags=os.O_RDONLY):
    """Only open regular media files, even if a staged or archived path was replaced."""
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        if not S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("StreamingLive media must be a regular file")
        yield handle


def _read_media(files, path: Path, limit: int) -> bytes:
    with _open_media(files.checked(path)) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("StreamingLive media exceeds the byte limit")
    return data


def _sync_frame(path: Path, byte_limit: int) -> int:
    """Validate the complete staged PNG before making it durable."""
    from PIL import Image

    with _open_media(path, os.O_RDWR) as handle:
        size = os.fstat(handle.fileno()).st_size
        if size > byte_limit:
            raise ValueError("Video frame exceeds max_frame_bytes")
        with Image.open(handle, formats=["PNG"]) as image:
            if image.width * image.height > _IMAGE_INPUT_PIXELS:
                raise ValueError("StreamingLive frame exceeds the pixel limit")
            image.verify()
        sync_file(handle.fileno())
    return size


def pcm_wav_sample_count(handle) -> int:
    """Verify complete 16 kHz mono PCM16 WAV samples and return the sample count."""
    with wave.open(handle, "rb") as recording:
        params = recording.getparams()
        if (params.nchannels, params.sampwidth, params.framerate, params.comptype) != (1, 2, 16000, "NONE"):
            raise ValueError("StreamingLive audio must be 16 kHz mono PCM16 WAV")
        count = params.nframes
        recording.setpos(max(0, count - 1))
        if not count or len(recording.readframes(1)) != 2:
            raise ValueError("StreamingLive audio requires complete non-empty WAV samples")
        return count


def _combined_usage(values):
    """Sum provider usage counters while retaining unchanged descriptive fields."""
    combined = {}
    for key in dict.fromkeys(key for value in values for key in value):
        entries = [value[key] for value in values if key in value]
        if all(type(entry) in (int, float) for entry in entries):
            combined[key] = sum(entries)
        elif all(isinstance(entry, dict) for entry in entries):
            combined[key] = _combined_usage(entries)
        elif all(entry == entries[0] for entry in entries):
            combined[key] = entries[0]
    return combined


def normalized_cues(raw, duration_ms):
    """Keep valid provider millisecond intervals; never infer timing from text length."""
    output = raw.get("output", {}) if isinstance(raw, dict) else {}
    if not isinstance(output, dict):
        return []
    sentences = output.get("sentences")
    if not isinstance(sentences, list):
        sentence = output.get("sentence")
        sentences = [sentence] if isinstance(sentence, dict) else []

    def convert(value):
        if not isinstance(value, dict):
            return None
        start, end, text = value.get("begin_time"), value.get("end_time"), value.get("text")
        if any(type(point) not in (int, float) or not math.isfinite(point) for point in (start, end)):
            return None
        if not isinstance(text, str) or not text.strip() or start < 0 or end <= start or end > duration_ms:
            return None
        start, end = round(start), round(end)
        return {"start_ms": start, "end_ms": end, "text": text} if end > start else None

    values = []
    for sentence in sentences:
        if not isinstance(sentence, dict):
            continue
        words = sentence.get("words", [])
        timed = [cue for word in words if (cue := convert(word)) is not None] if isinstance(words, list) else []
        if timed:
            values.extend(timed)
        elif (cue := convert(sentence)) is not None:
            values.append(cue)
    return sorted(
        {(value["start_ms"], value["end_ms"], value["text"]): value for value in values}.values(),
        key=lambda value: (value["start_ms"], value["end_ms"]),
    )


class MediaCaptureError(RuntimeError):
    """A capture or decoding failure."""


class MediaDisconnectedError(MediaCaptureError):
    """A continuous media source ended before its owner asked it to stop."""


class PlaylistEnded(MediaCaptureError):
    """An HLS playlist finished normally and would replay if reopened."""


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


def _closed_window(line, path, session_start):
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
    return path, start, end, session_start + timedelta(milliseconds=round(end * 1000))


async def _discard(reader):
    while await reader.read(65536):
        pass


async def _watch_input(reader, state):
    """Keep media and HTTP status diagnostics without retaining addresses or headers."""
    fragment = ""
    while chunk := await reader.read(65536):
        fragment = (fragment + chunk.decode(errors="replace"))[-16384:]
        match = re.search(r"Input #0, ([A-Za-z0-9_]+)", fragment)
        if match:
            state["format"] = match.group(1)
        if _FINITE_DURATION.search(fragment):
            state["finite"] = True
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


async def capture_windows(*, options: "_CaptureOptions", directory: Path):
    """Decode closed windows while an independent producer bounds and reaps the network input."""
    runner = LocalProcessBackend()
    # Reserve one slot for completion, even when the consumer is busy committing a window.
    queue = asyncio.Queue(maxsize=options.max_pending_segments + 1)
    with (
        tempfile.TemporaryDirectory(prefix="reme-live-media-") as temporary,
        tempfile.TemporaryDirectory(prefix=".capture-", dir=directory) as staging,
    ):
        root = Path(temporary)
        input_args = [
            options.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "info",
            "-rw_timeout",
            str(round(options.read_timeout_seconds * 1_000_000)),
            "-protocol_whitelist",
            "http,https,tcp,tls,crypto",
        ]
        if options.headers:
            input_args += ["-headers", "".join(f"{name}: {value}\r\n" for name, value in options.headers.items())]
        input_args += ["-copyts", "-start_at_zero", "-re", "-i", options.uri]
        command = [
            *input_args,
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c",
            "copy",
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
            session_start = datetime.now(timezone.utc)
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
                    if input_state.get("format") not in (None, "hls", "flv", "live_flv"):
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
                        status = input_state.get("http_status")
                        if not code and number and input_state.get("format") == "hls":
                            # A live playlist can gain ENDLIST or stall; both produce a clean FFmpeg EOF.
                            if not input_state.get("finite"):
                                probe = await runner.exec_shell(
                                    [*input_args, "-t", "0", "-c", "copy", "-f", "null", "-"],
                                    timeout=options.read_timeout_seconds,
                                )
                                input_state["finite"] = not probe.exit_code and _FINITE_DURATION.search(
                                    probe.stderr.decode(errors="replace"),
                                )
                            if input_state.get("finite"):
                                raise PlaylistEnded("HLS playlist ended")
                        if code or status:
                            detail = f" (HTTP {status})" if status else ""
                            raise MediaDisconnectedError(f"Live-media input exited unsuccessfully{detail}")
                        return
                    if queue.qsize() >= options.max_pending_segments:
                        raise MediaCaptureError("Live-media processing backlog exceeded")
                    queue.put_nowait(_closed_window(line, path, session_start))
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
                # The muxer can close a GOP before its final presentation time.
                await asyncio.sleep((captured_at - datetime.now(timezone.utc)).total_seconds())
                yield window
            await producer
        finally:
            producer.cancel()
            await finish_cleanup(asyncio.gather(producer, return_exceptions=True))


class _CaptureOptions(BaseModel):
    """Media capture settings for one configured source."""

    model_config = ConfigDict(allow_inf_nan=False, strict=True, hide_input_in_errors=True)

    source_id: LiveSourceId
    uri: str = Field(min_length=1, repr=False)
    reconnect_delay_seconds: float = Field(default=1, ge=0)
    headers: dict[HeaderName, HeaderValue] | None = Field(default=None, repr=False)
    sample_fps: float = Field(default=0.1, gt=0, le=60)
    segment_seconds: float = Field(default=120, gt=0, le=300)
    max_pending_segments: int = Field(default=2, ge=1, le=20)
    max_frame_bytes: int = Field(default=MAX_FRAME_BYTES, gt=0)
    max_audio_bytes: int = Field(default=DEFAULT_AUDIO_BYTES, gt=0)
    transcribe_audio: bool = True
    read_timeout_seconds: float = Field(default=20, gt=0)
    ffmpeg: str = Field(default="ffmpeg", min_length=1)


class _RoomCollection:
    """Rebuild from the room journals once, then track only outstanding deliveries."""

    def __init__(self):
        self.collected = None
        self.pending = None
        self.remaining = {}
        self.errors = {}
        self.rejection = None

    def restore(self, manager, source_id):
        """Read each committed window, including windows still awaiting ASR."""
        resource_dir = manager.app_context.app_config.resource_dir
        root = manager.files.path(f"{resource_dir}/{StreamingLiveStep.source}/{source_id}")
        for path in root.glob("*/.collection.json"):
            try:
                journal = manager.collection_journal(path, source_id, allow_unowned=True)
                if journal is not None:
                    stamp, batch = journal
                    self.observe(path.parent, batch, stamp)
            except (OSError, ValueError) as exc:
                self.errors[path.parent] = str(exc)[:2000]

    def observe(self, package, batch, stamp=None):
        """Replace one window's pending recipients after its journal is committed."""
        if stamp and (self.collected is None or stamp > self.collected):
            self.collected = stamp
        rejected = batch.get("rejected", {})
        remaining = len(set(batch.get("runtime_names", ())) - set(batch.get("delivered_to", ())) - set(rejected))
        previous = self.remaining.pop(package, 0)
        if remaining:
            self.remaining[package] = remaining
        self.pending = (self.pending or 0) + remaining - previous
        self.errors.pop(package, None)
        if remaining and batch.get("last_error"):
            self.errors[package] = str(batch["last_error"])[:2000]
        if rejected:
            self.rejection = str(rejected)[:2000]

    def view(self):
        """Read the projection without visiting packages already on disk."""
        return {
            "last_collected_at": self.collected.isoformat() if self.collected else None,
            "pending_delivery_count": self.pending,
            "last_error": next(reversed(self.errors.values()), self.rejection),
        }


@R.register("streaming_live_step")
class StreamingLiveStep(BaseConnectorStep):
    """Publish completed windows through the configured Connector and its Runtime recipients."""

    source = "streaming_live"
    collection_type = _RoomCollection
    providers = {"bilibili": bilibili_room_url}
    files: WorkspaceFiles
    collection: _RoomCollection
    loop: asyncio.AbstractEventLoop
    asr: BaseASR = Ref(BaseASR, ComponentEnum.ASR)
    connector_manager: ConnectorManager = Ref(ConnectorManager, ComponentEnum.CONNECTOR_MANAGER)

    def event_payloads(self, metadata):
        """The first payload describes the segment or the capture failure."""
        return [metadata.files[0].path]

    async def delivery_enabled(self):
        return self.connector_manager.sources[self.connector_job].enabled

    def _snapshot_source(self):
        """Freeze the room's current recipients and display name for the next window."""
        source = self.connector_manager.sources[self.connector_job]
        self.runtime_names = source.runtime_names
        self.source_ref = SourceRef(source_id=source.source_id, name=source.name, trigger_type="event")

    async def deliver_batch(self, events, batch, save, manifest):
        async def persist(value):
            await save(value)
            self.collection.observe(manifest.parent, value)

        while True:
            try:
                delivered = await super().deliver_batch(
                    events,
                    batch,
                    lambda value: finish_cleanup(persist(value)),
                    manifest,
                )
                break
            except ResourceDeliveryError:
                await asyncio.sleep(self.connector_manager.reconnect_seconds)
        if delivered and events[0].paths[-1].endswith("/failure.json"):
            # A recovered terminal event stops the worker just like a newly delivered one.
            self.context.response.answer["failure"] = events[0].description
            return False
        return delivered

    async def execute(self):
        options = _CaptureOptions.model_validate({**self.kwargs, **self.context.data, "source_id": self.connector_job})
        self.files = WorkspaceFiles(self.workspace_path)
        self.collection = self.connector_manager.live_collections[self.connector_job]
        self.loop = asyncio.get_running_loop()
        root = self.files.path(self.config_value("resource_dir"))
        if root == self.files.workspace:
            raise ValueError("resource_dir must be a workspace subdirectory")
        source = self.files.checked(root / self.source / options.source_id)
        self.require_paths(source)
        self.context.response.answer = {}
        if await self.flush_deliveries(source, directories="*"):
            async with aclosing(self._resources(options, source)) as resources:
                async for manifest in resources:
                    if not await self.deliver_resource(manifest):
                        break
        return self.context.response

    async def _resources(self, options, source):
        """Publish resource manifests; inbox failures are retried independently of media failures."""

        def pending_windows():
            windows = []
            for pending in source.glob(f"*/{_PENDING_MANIFEST}"):
                segment = StreamingLiveSegment.model_validate_json(self.files.read(pending.with_name("segment.json")))
                windows.append((pending.parent, segment))
            return sorted(windows, key=lambda item: item[1].started_at)

        for target, segment in await asyncio.to_thread(pending_windows):
            await self._publish(options, target, segment)
            yield target / RESOURCE_METADATA_FILENAME
        reconnects = 0
        while True:
            try:
                async with aclosing(self._packages(options, source)) as packages:
                    async for target, segment in packages:
                        self.connector_manager.statuses[self.connector_job].update(connected=True, last_error=None)
                        await self._publish(options, target, segment)
                        yield target / RESOURCE_METADATA_FILENAME
                        reconnects = 0
                raise MediaDisconnectedError("Live media ended")
            except Exception as exc:
                self.connector_manager.statuses[self.connector_job]["connected"] = False
                disconnected = isinstance(exc, (SourceResolutionError, MediaDisconnectedError, MediaReadTimeout))
                if disconnected and reconnects < _MAX_RECONNECT_ATTEMPTS:
                    reconnects += 1
                    await asyncio.sleep(options.reconnect_delay_seconds)
                    continue
                reason = "reconnect_exhausted" if disconnected else "processing_failed"
                if isinstance(exc, PlaylistEnded):
                    reason = "stream_ended"
                target = self.files.checked(source / uuid4().hex)
                now = datetime.now(timezone.utc)
                self.require_paths(target)
                await complete_in_thread(
                    self.files.write_json,
                    target / "failure.json",
                    {"reason": reason, "error": type(exc).__name__},
                )
                metadata = ResourceMetadata(
                    dataclass=type(self).__name__,
                    source=self.source,
                    created_at=now,
                    modified_at=now,
                    description=f"Live source {options.source_id} stopped: {reason} ({type(exc).__name__}).",
                    files=[{"path": "failure.json"}],
                )
                self._snapshot_source()
                await complete_in_thread(self._save_resource, target, metadata)
                notify_overview(self)
                self.context.response.answer["failure"] = metadata.description
                yield target / RESOURCE_METADATA_FILENAME
                return

    def _save_resource(self, target, metadata, *, staging=None):
        """Stage the final paths and recipients with the media, before ASR or delivery."""
        directory = staging or target
        self.require_paths(target / RESOURCE_METADATA_FILENAME, *(directory / item.path for item in metadata.files))
        stamp = self.write_collection(self.files, directory)
        if self.remote_client or self.runtime_names:
            self.prepare_delivery(target, metadata, staging=staging)
        filename = _PENDING_MANIFEST if staging else RESOURCE_METADATA_FILENAME
        self.files.write_json(directory / filename, metadata.model_dump(mode="json"))
        if staging:
            staging.rename(target)
            sync_directory(target.parent)
        self.loop.call_soon_threadsafe(self.collection.observe, target, {"runtime_names": self.runtime_names}, stamp)

    async def _packages(self, options, source):
        """Commit the next closed window while the caller publishes the preceding one."""
        resolved = await resolve_source(options)
        files = self.files
        # pylint: disable-next=protected-access
        await complete_in_thread(lambda: files._mkdir(files.checked(source)))
        session = uuid4().hex
        async with aclosing(capture_windows(options=resolved, directory=source)) as windows:

            async def next_package():
                window = await anext(windows, None)
                if window is None:
                    return None
                self._snapshot_source()
                return await complete_in_thread(self._commit_window, source, options, window, session)

            incoming = asyncio.create_task(next_package())
            try:
                while (package := await incoming) is not None:
                    incoming = asyncio.create_task(next_package())
                    yield package
            finally:
                incoming.cancel()
                await finish_cleanup(asyncio.gather(incoming, return_exceptions=True))

    def _commit_window(self, source, options, window, session):
        """Commit the staged originals and manifest before transcription or event publication."""
        files = self.files
        stage = files.checked(window.directory)
        target = files.checked(source / uuid4().hex)
        self.require_paths(stage, target)
        if source not in stage.parents:
            raise ValueError("Captured media must be staged inside its source directory")
        start_ms, end_ms = round(window.start_seconds * 1000), round(window.end_seconds * 1000)
        started = window.captured_at - timedelta(milliseconds=end_ms - start_ms)
        frames_dir = files.checked(stage / "frames")
        images = sorted(frames_dir.glob("*.png"))
        if not images or len(images) != len(window.offsets_ms):
            raise MediaCaptureError("Captured window has invalid sampled frame count or timestamps")
        frames, total = [], 0
        for image, offset in zip(images, window.offsets_ms):
            total += _sync_frame(files.checked(image), min(options.max_frame_bytes, MAX_FRAME_BYTES))
            if total > _MAX_MEDIA_BYTES:
                raise ValueError("Decoded video window exceeds byte limit")
            frames.append(
                StreamingLiveFrame(
                    id=image.stem,
                    path=f"frames/{image.name}",
                    offset_ms=offset,
                    captured_at=started + timedelta(milliseconds=offset),
                ),
            )
        audio = None
        path = files.checked(stage / "audio.wav")
        if path.exists():
            with _open_media(path, os.O_RDWR) as handle:
                if os.fstat(handle.fileno()).st_size > min(options.max_audio_bytes, MAX_AUDIO_BYTES):
                    raise ValueError("Live audio exceeds max_audio_bytes")
                seconds = pcm_wav_sample_count(handle) / 16000
                if abs(seconds - (window.end_seconds - window.start_seconds)) > 0.002:
                    raise MediaCaptureError("Captured audio duration does not match its media window")
                audio = StreamingLiveAudio(end_offset_ms=min(round(seconds * 1000), end_ms - start_ms))
                sync_file(handle.fileno())
        segment = StreamingLiveSegment(
            source_id=options.source_id,
            segment_id=target.name,
            capture_session_id=session,
            started_at=started,
            ended_at=window.captured_at,
            media_start_ms=start_ms,
            media_end_ms=end_ms,
            sample_fps=options.sample_fps,
            frames=frames,
            audio=audio,
        )
        sync_directory(frames_dir)
        files.write_json(stage / "segment.json", segment.model_dump(mode="json"))
        metadata = ResourceMetadata(
            dataclass=type(self).__name__,
            source=self.source,
            created_at=segment.started_at,
            modified_at=segment.ended_at,
            description=(
                f"Live source {segment.source_id}; media window {segment.media_start_ms}–{segment.media_end_ms}ms. "
                "See segment.json for sampled frames, audio and transcript. "
                "Speech timestamps are relative to the audio."
            ),
            files=[{"path": path} for path in segment.payload_paths],
        )
        self._save_resource(target, metadata, staging=stage)
        return target, segment

    async def _transcribe_audio(self, audio, duration_ms):
        """Recognize exact WAV sample slices, then return one source-window transcript."""
        with wave.open(BytesIO(audio), "rb") as recording:
            frame_limit = recording.getframerate() * _ASR_MAX_SECONDS
            if recording.getnframes() <= frame_limit:
                result = await self.asr.transcribe(audio, audio_format="wav", sample_rate=16000)
                payload = result.model_dump()
                if not result.text.strip():
                    payload["text"] = ""
                    return StreamingLiveTranscript(status="no_speech", **payload)
                return StreamingLiveTranscript(
                    status="transcribed",
                    cues=normalized_cues(result.raw, duration_ms),
                    **payload,
                )
            # Distribute the samples evenly so a GOP overrun does not create a millisecond tail request.
            count = (recording.getnframes() + frame_limit - 1) // frame_limit
            frame_limit = (recording.getnframes() + count - 1) // count
            chunks, cues = [], []
            while recording.tell() < recording.getnframes():
                offset_ms = round(recording.tell() * 1000 / recording.getframerate())
                samples = recording.readframes(frame_limit)
                encoded = BytesIO()
                with wave.open(encoded, "wb") as part:
                    part.setparams(recording.getparams())
                    part.writeframes(samples)
                length_ms = len(samples) * 1000 / 32000
                result = await self.asr.transcribe(encoded.getvalue(), audio_format="wav", sample_rate=16000)
                chunks.append({"start_ms": offset_ms, "end_ms": offset_ms + round(length_ms), **result.model_dump()})
                if result.text.strip():
                    for cue in normalized_cues(result.raw, min(length_ms, duration_ms - offset_ms)):
                        cues.append(
                            {**cue, "start_ms": cue["start_ms"] + offset_ms, "end_ms": cue["end_ms"] + offset_ms},
                        )
        text = "\n".join(chunk["text"] for chunk in chunks if chunk["text"].strip())
        return StreamingLiveTranscript(
            status="transcribed" if text else "no_speech",
            text=text,
            model=chunks[0]["model"],
            usage=_combined_usage([chunk["usage"] for chunk in chunks]),
            raw={"chunks": chunks},
            cues=cues,
        )

    async def _publish(self, options, target, segment):
        """Complete the resource before submitting its ordinary observation event."""
        files = self.files
        if segment.audio is None:
            transcript = StreamingLiveTranscript(status="no_audio")
        elif not options.transcribe_audio:
            transcript = StreamingLiveTranscript(status="disabled")
        else:
            path = target / segment.audio.path
            limit = min(options.max_audio_bytes, MAX_AUDIO_BYTES)
            audio = await complete_in_thread(_read_media, files, path, limit)
            duration_ms = segment.audio.end_offset_ms - segment.audio.start_offset_ms
            try:
                transcript = await self._transcribe_audio(audio, duration_ms)
            except Exception as exc:
                transcript = StreamingLiveTranscript(status="failed", raw={"error": type(exc).__name__})
                self.logger.warning(f"Transcription failed for {segment.segment_id}: {type(exc).__name__}")

        def publish():
            files.write_json(target / segment.transcript_path, transcript.model_dump())
            files.checked(target / _PENDING_MANIFEST).replace(files.checked(target / RESOURCE_METADATA_FILENAME))
            sync_directory(target)

        await complete_in_thread(publish)
        notify_overview(self)
