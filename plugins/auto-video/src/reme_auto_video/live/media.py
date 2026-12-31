"""Resolve Bilibili room pages and sample successive windows of one continuous FFmpeg input."""

import asyncio
import re
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

PROVIDER = "bilibili"
_API = "https://api.live.bilibili.com/xlive/web-room/v2/index/getRoomPlayInfo"
_USER_AGENT = "Mozilla/5.0"
_READ_TIMEOUT = 20
_MAX_WINDOW_BYTES = 128 * 1024 * 1024
MAX_FRAMES = 32


def normalize_url(url: str) -> str:
    """Keep the numeric room ID and discard share-link tracking parameters."""
    room = re.fullmatch(r"https?://live\.bilibili\.com/(?:blanc/)?([1-9][0-9]*)/?(?:[?#].*)?", url, re.I | re.ASCII)
    if not room:
        raise ValueError("Expected a numeric Bilibili live room URL")
    return f"https://live.bilibili.com/{room[1]}"


async def _resolve(room):
    params = {
        "room_id": room.rsplit("/", 1)[1],
        "platform": "web",
        "protocol": "0,1",
        "format": "0,1,2",
        "codec": "0,1,2",
        "qn": 0,
    }
    async with httpx.AsyncClient(timeout=_READ_TIMEOUT) as client:
        result = await client.get(_API, params=params, headers={"User-Agent": _USER_AGENT, "Referer": room})
        result.raise_for_status()
        data = result.json().get("data") or {}
    if data.get("live_status") != 1:
        raise RuntimeError("Live room is offline or unavailable")
    formats = {
        fmt["format_name"]: fmt for stream in data["playurl_info"]["playurl"]["stream"] for fmt in stream["format"]
    }
    for preferred in ("ts", "fmp4", "flv"):
        for codec in formats.get(preferred, {}).get("codec", []):
            if codec["codec_name"] == "avc" and codec["url_info"]:
                server = codec["url_info"][0]
                url = server["host"] + codec["base_url"] + server["extra"]
                if url.startswith(("https://", "http://")):
                    return url
    raise RuntimeError("No supported HLS or HTTP-FLV stream")


@asynccontextmanager
async def _ffmpeg(executable, *args, diagnostics=False):
    proc = await asyncio.create_subprocess_exec(
        executable,
        "-nostdin",
        "-hide_banner",
        "-nostats",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT if diagnostics else asyncio.subprocess.DEVNULL,
    )
    try:
        yield proc
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.communicate()


async def _decode(ffmpeg, path, start, end, origin, interval):
    async def run(*args):
        async with _ffmpeg(ffmpeg, "-copyts", "-i", str(path), *args, diagnostics=True) as proc:
            log, _ = await asyncio.wait_for(proc.communicate(), timeout=60)
            if proc.returncode:
                raise RuntimeError("Failed to decode live segment")
            return log

    with TemporaryDirectory(dir=path.parent) as folder:
        root = Path(folder)
        sample = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{interval})'"
        # A late keyframe can extend a segment. Cap samples before showinfo records their timestamps.
        filters = f"{sample},trim=end_frame={MAX_FRAMES},scale=1280:720:force_original_aspect_ratio=decrease,showinfo"
        log = await run("-map", "0:v:0", "-vf", filters, "-fps_mode", "vfr", "-q:v", "3", str(root / "%06d.jpg"))
        timestamps = re.findall(rb"\bpts_time:\s*(-?[\d.eE+]+)", log)
        if not timestamps:
            raise RuntimeError("No sampled frames")
        frames = [
            (origin + timedelta(seconds=float(ts)), frame.read_bytes())
            for ts, frame in zip(timestamps, sorted(root.glob("*.jpg")), strict=True)
        ]
        audio = None
        if re.search(rb"Stream #0:\d+[^\n]*Audio:", log):
            wav = root / "audio.wav"
            trim = f"atrim=start={start}:end={end},asetpts=PTS-{start}/TB,aresample=16000:first_pts=0"
            await run("-map", "0:a:0", "-af", trim, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav))
            audio = wav.read_bytes()
        return frames, audio


async def _watch(proc, root):
    """Stop an oversized window or a backed-up stream even while the consumer is busy."""
    previous, stalled = {}, 0
    while proc.returncode is None:
        await asyncio.sleep(1)
        sizes = {path: path.stat().st_size for path in root.glob("*.mkv")}
        stalled = stalled + 1 if sizes == previous else 0
        previous = sizes
        if stalled >= _READ_TIMEOUT or len(sizes) > 3 or max(sizes.values(), default=0) > _MAX_WINDOW_BYTES:
            proc.kill()
            return


async def capture(url: str, *, ffmpeg: str, segment_seconds: int, frame_interval_seconds: int):
    """Yield UTC bounds, timestamped JPEGs and an optional 16 kHz mono WAV for each closed segment."""
    room = normalize_url(url)
    media = await _resolve(room)
    with TemporaryDirectory(prefix="reme-live-") as folder:
        root = Path(folder)
        async with _ffmpeg(
            ffmpeg,
            "-rw_timeout",
            str(_READ_TIMEOUT * 1_000_000),
            "-protocol_whitelist",
            "http,https,tcp,tls,crypto",
            "-headers",
            f"User-Agent: {_USER_AGENT}\r\nReferer: {room}\r\n",
            "-copyts",
            "-start_at_zero",
            "-re",
            "-i",
            media,
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c",
            "copy",
            "-f",
            "segment",
            "-segment_time",
            str(segment_seconds),
            "-segment_format_options",
            "flush_packets=1",
            "-segment_list",
            "pipe:1",
            "-segment_list_type",
            "csv",
            str(root / "%08d.mkv"),
        ) as proc:
            watch = asyncio.create_task(_watch(proc, root))
            origin = datetime.now(UTC)
            try:
                while True:
                    line = await asyncio.wait_for(proc.stdout.readline(), timeout=segment_seconds + _READ_TIMEOUT)
                    if not line:
                        raise RuntimeError("Live media disconnected")
                    name, begin, finish = line.decode("ascii").split(",")
                    path = root / name
                    start, end = float(begin), float(finish)
                    if (
                        path.stat().st_size > _MAX_WINDOW_BYTES
                        or not 0 < end - start <= segment_seconds + _READ_TIMEOUT
                    ):
                        raise RuntimeError("Invalid or oversized live segment")
                    frames, audio = await _decode(ffmpeg, path, start, end, origin, frame_interval_seconds)
                    # FFmpeg flushes a partial final segment on EOF. Only publish after a cut.
                    if not (root / f"{int(path.stem) + 1:08d}.mkv").exists():
                        raise RuntimeError("Live media ended before the next segment")
                    path.unlink()
                    yield origin + timedelta(seconds=start), origin + timedelta(seconds=end), frames, audio
            finally:
                watch.cancel()
                await asyncio.gather(watch, return_exceptions=True)
