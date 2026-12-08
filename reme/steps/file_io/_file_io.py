"""Encoding-aware file IO, output truncation, and per-path write locks."""

import codecs
import os
from pathlib import Path
from secrets import token_hex
from stat import S_IMODE
from typing import Iterable

import aiofiles
import aiofiles.os

from ...constants import DEFAULT_MAX_BYTES, MAX_FILE_READ_BYTES, TRUNCATION_NOTICE_MARKER
from ...schema import FileChunk
from ...utils.async_utils import complete_in_thread
from ...utils.files.file_version import FileChangedError, check_file_version
from ...utils.logger_utils import get_logger

logger = get_logger(log_to_file=False)

# ---------------------------------------------------------------------------
# Encoding detection
# ---------------------------------------------------------------------------

_STANDARD_TEXT_EXTS = {
    ".md",
    ".py",
    ".js",
    ".ts",
    ".json",
    ".yaml",
    ".yml",
    ".html",
    ".css",
    ".xml",
    ".log",
    ".conf",
    ".ini",
    ".txt",
    ".sh",
}
_NON_STANDARD_EXTS = {".csv", ".bat", ".cmd", ".reg"}


def _try_decode(data: bytes, encodings: Iterable[str]) -> tuple[str, str] | None:
    """Return ``(text, encoding)`` for the first encoding that decodes ``data`` cleanly."""
    for enc in encodings:
        try:
            return data.decode(enc), enc
        except (UnicodeDecodeError, LookupError):
            continue
    return None


def _decode_known_file(data: bytes, file_extension: str, *, errors: str = "replace") -> tuple[str, str]:
    """Decode file bytes using the extension as a hint. Returns ``(text, encoding)``."""
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            pass

    ext = (file_extension or "").lower()

    if ext in _STANDARD_TEXT_EXTS:
        try:
            return data.decode("utf-8-sig"), "utf-8"
        except UnicodeDecodeError:
            pass

    if ext in _NON_STANDARD_EXTS:
        result = _try_decode(data, ("utf-8-sig", "gbk"))
        if result is not None:
            text, enc = result
            return text, "utf-8" if enc == "utf-8-sig" else enc

    return data.decode("utf-8", errors=errors), "utf-8"


# ---------------------------------------------------------------------------
# File read / write
# ---------------------------------------------------------------------------


async def read_file_safe(
    file_path,
    max_bytes: int = MAX_FILE_READ_BYTES,
    *,
    require_complete: bool = False,
) -> tuple[str, str]:
    """Read file in byte mode and decode using extension-aware strategy.

    With ``require_complete``, reject oversized, truncated or undecodable input.
    """
    stat = await aiofiles.os.stat(str(file_path))
    if require_complete and stat.st_size > max_bytes:
        raise ValueError(f"file size {stat.st_size} exceeds read limit of {max_bytes} bytes")
    read_size = min(stat.st_size, max_bytes)
    async with aiofiles.open(str(file_path), "rb") as f:
        data = await f.read(read_size)
        if require_complete and await f.read(1):
            raise ValueError("file changed during read; refusing to return incomplete contents")
    return _decode_known_file(data, Path(file_path).suffix, errors="strict" if require_complete else "replace")


async def read_file_lines_safe(
    file_path,
    start_line: int,
    end_line: int | None,
    *,
    max_collect_bytes: int = DEFAULT_MAX_BYTES * 2,
) -> tuple[str, int, str]:
    """Read a 1-based inclusive line range without loading the full file.

    Returns ``(text, total_lines, encoding)``.
    """
    encoding = await detect_file_encoding(file_path)
    lines: list[str] = []
    collected_bytes = 0
    total = 0
    async with aiofiles.open(str(file_path), "r", encoding=encoding, errors="replace") as f:
        async for line in f:
            total += 1
            if total >= start_line and (end_line is None or total <= end_line):
                if collected_bytes < max_collect_bytes:
                    cleaned = line.rstrip("\n")
                    lines.append(cleaned)
                    collected_bytes += len(cleaned.encode(encoding, errors="replace")) + 1
    return "\n".join(lines), total, encoding


async def detect_file_encoding(file_path, sniff_bytes: int = 8192) -> str:
    """Detect the encoding of an existing file so writes can preserve it."""
    try:
        async with aiofiles.open(str(file_path), "rb") as f:
            data = await f.read(sniff_bytes)
    except Exception:
        return "utf-8"
    _, enc = _decode_known_file(data, Path(file_path).suffix)
    return enc


async def _encode_utf16_for_file(path: Path, content: str) -> bytes:
    """Keep an existing UTF-16 signature, using native order for a new file."""
    try:
        async with aiofiles.open(path, "rb") as f:
            signature = await f.read(2)
    except (FileNotFoundError, PermissionError):
        # Direct writers also support new and write-only destinations.
        signature = b""
    if signature == codecs.BOM_UTF16_BE:
        return signature + content.encode("utf-16-be")
    if signature == codecs.BOM_UTF16_LE:
        return signature + content.encode("utf-16-le")
    return content.encode("utf-16")


async def write_file_safe(
    file_path: Path,
    content: str | bytes,
    encoding: str = "utf-8",
    *,
    max_bytes: int | None = None,
    expected_version: os.stat_result | None = None,
    exclusive: bool = False,
) -> None:
    """Publish complete bytes, optionally requiring the original file version.

    When ``exclusive`` is true, fail if the target already exists instead of
    replacing it. This is useful for names that must be claimed without a
    check-then-write race.
    """
    if isinstance(content, str):
        try:
            if codecs.lookup(encoding).name == "utf-16":
                payload = await _encode_utf16_for_file(file_path, content)
            else:
                payload = content.encode(encoding)
        except (UnicodeEncodeError, LookupError):
            logger.warning(
                "write_file_safe: %r cannot encode all chars, falling back to utf-8",
                encoding,
            )
            payload = content.encode("utf-8")
    else:
        payload = content
    if max_bytes is not None and len(payload) > max_bytes:
        raise ValueError(f"file size {len(payload)} exceeds the editor limit of {max_bytes} bytes")
    file_path.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        flags = os.O_WRONLY | getattr(os, "O_BINARY", 0)
        # Check OS write access without truncating the existing bytes.
        try:
            existing_fd = os.open(file_path, flags)
        except FileNotFoundError:
            mode = None
        else:
            try:
                mode = S_IMODE(os.fstat(existing_fd).st_mode)
            finally:
                os.close(existing_fd)

        temporary = file_path.parent / f".reme-{token_hex(16)}.tmp"
        fd = os.open(temporary, flags | os.O_CREAT | os.O_EXCL, 0o600 if mode is not None else 0o666)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
            if mode is not None:
                os.chmod(temporary, mode)
            if exclusive:
                # Atomically publish without replacing a destination another
                # writer may have created after our initial scan.
                try:
                    os.link(temporary, file_path)
                except FileExistsError:
                    raise
                except OSError:
                    # Some filesystems do not support hard links. Claim the
                    # name exclusively, then replace our placeholder with the
                    # complete temporary file.
                    claim_fd = os.open(file_path, flags | os.O_CREAT | os.O_EXCL, 0o666)
                    try:
                        claimed_stat = os.fstat(claim_fd)
                    finally:
                        os.close(claim_fd)
                    try:
                        os.replace(temporary, file_path)
                    except BaseException:
                        try:
                            current_stat = os.stat(file_path, follow_symlinks=False)
                        except FileNotFoundError:
                            pass
                        else:
                            if (current_stat.st_dev, current_stat.st_ino) == (
                                claimed_stat.st_dev,
                                claimed_stat.st_ino,
                            ):
                                os.unlink(file_path)
                        raise
            else:
                if expected_version is not None:
                    try:
                        current = file_path.lstat()
                    except FileNotFoundError as exc:
                        raise FileChangedError(f"File disappeared: {file_path}") from exc
                    check_file_version(file_path, expected_version, current)
                os.replace(temporary, file_path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    await complete_in_thread(publish)


# ---------------------------------------------------------------------------
# Output truncation
# ---------------------------------------------------------------------------


def truncate_text_output(
    text: str,
    *,
    start_line: int = 1,
    total_lines: int = 0,
    max_bytes: int = DEFAULT_MAX_BYTES,
    file_path: str | None = None,
    encoding: str = "utf-8",
) -> str:
    """Truncate text by bytes preserving line integrity; append a continuation notice."""
    if not text or max_bytes <= 0:
        return text

    try:
        text_bytes = text.encode(encoding)
        if len(text_bytes) <= max_bytes:
            return text

        truncated = text_bytes[:max_bytes]
        result = truncated.decode(encoding, errors="ignore")
        newline_count = result.count("\n")
        next_line = start_line + max(1, newline_count)

        if next_line <= total_lines:
            read_from = next_line
        elif start_line < total_lines:
            read_from = total_lines
        else:
            return result

        notice = (
            TRUNCATION_NOTICE_MARKER + f"\nThe output above was truncated."
            f"\nThe full content is saved to the file and contains {total_lines} lines in total."
            f"\nThis excerpt starts at line {start_line} and covers the next {max_bytes} bytes."
            f"\nIf the current content is not enough, call `read` with file={file_path or ''} "
            f"start_line={read_from} to read more."
        )
        return result + notice
    except Exception:
        logger.warning("truncate_text_output failed, returning original text", exc_info=True)
        return text


def truncate_session_output(
    text: str,
    *,
    start_line: int = 1,
    total_lines: int = 0,
    max_bytes: int = DEFAULT_MAX_BYTES,
    file_path: str | None = None,
    encoding: str = "utf-8",
) -> str:
    """Render session jsonl lines then truncate by bytes preserving line integrity.

    Each line of *text* is expected to be a serialized ``Msg`` JSON from a raw
    session transcript (``*.jsonl``). Lines are first rendered via
    :func:`~reme.steps.index._source_format.render_session_chunk_lines` — one
    message per line as ``[speaker @ created_at] content`` with internal
    newlines flattened — and then truncated with the same byte-budget logic
    as :func:`truncate_text_output`.
    """
    if not text or max_bytes <= 0:
        return text

    # Render each jsonl line into a human-readable [speaker @ time] content line.
    # Import locally to avoid a hard dependency from file_io on the index package
    # at module load time; the import is safe (no circular dependency).
    from ..index._source_format import render_session_chunk_lines

    chunk = FileChunk(text=text)
    rendered_lines = render_session_chunk_lines(chunk)
    rendered_text = "\n".join(rendered_lines)

    # Reuse the same byte-budget truncation as truncate_text_output.
    return truncate_text_output(
        rendered_text,
        start_line=start_line,
        total_lines=total_lines,
        max_bytes=max_bytes,
        file_path=file_path,
        encoding=encoding,
    )
