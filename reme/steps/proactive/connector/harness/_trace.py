"""Text and attachments retained in normalized tool records."""

import json
import re
from hashlib import sha256

from .....utils.redaction import is_secret_field, redact_url

_SECRET = re.compile(
    r"(?i:\bBearer)[ \t]+[\w.~+/=-]{16,}|\bsk-[\w-]{16,}|\bAKIA[A-Z0-9]{16}\b",
)
_ASSIGNMENT = re.compile(
    r"""(?ix)(\b(?:[\w-]*[_-])?(?:api[_-]?key|token|secret|password|authorization|cookie)\b["']?\s*[:=]\s*)"""
    r"""("(?:\\.|[^"\\\n])*"|'[^'\n]*'|[^\s,;&}]+)""",
)
_AUTH_HEADER = re.compile(r"(?i)(\bAuthorization[ \t]*:[ \t]*(?:Basic|Bearer))[ \t]+[^\s\"',;]+")
_COOKIE_HEADER = re.compile(r"""(?im)(\b(?:Set-)?Cookie[ \t]*:[ \t]*)[^"'\r\n]+""")
_URL = re.compile(r"""https?://[^\s"'<>]+""")
_TOOL_BYTES = 8192

# Keep completed-turn metadata well within the Inbox's 32 KiB per-event budget.
MAX_PACKAGE_TURNS = 256


def completed_turn_ids(rows):
    """Identify completed QA turns independently of messages, tools and packages."""
    return {
        sha256(f"{row['harness']}\0{row['session_id']}\0{row['turn_id']}".encode()).hexdigest()
        for row in rows
        if row["role"] == "assistant" and row.get("phase") == "final_answer" and row.get("turn_id")
    }


def redact_text(value):
    """Mask common credentials before writing either a resource or a parsing checkpoint."""
    value = _URL.sub(lambda match: redact_url(match[0]), value)
    value = _AUTH_HEADER.sub(r"\1 ***", value)
    value = _COOKIE_HEADER.sub(r"\1***", value)
    value = _SECRET.sub("***", value)

    def mask(match):
        literal = match[2]
        quote = literal[0] if literal[0] in {"'", '"'} else ""
        return f"{match[1]}{quote}***{quote}"

    return _ASSIGNMENT.sub(mask, value)


def _clean(value):
    if isinstance(value, dict):
        return {key: "***" if is_secret_field(key, item) else _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return redact_text(value) if isinstance(value, str) else value


def tool_text(value):
    """Keep a bounded, redacted rendering, including the tail of command output."""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    value = _clean(value)
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    data = text.encode()
    if len(data) <= _TOOL_BYTES:
        return text
    half = _TOOL_BYTES // 2
    return data[:half].decode(errors="ignore") + "\n[… truncated …]\n" + data[-half:].decode(errors="ignore")


def tool_output(value):
    """Separate native content-block images from the textual tool result."""
    if not isinstance(value, list):
        return tool_text(value), []
    text, images = [], []
    for part in value:
        if isinstance(part, dict) and part.get("type") in {"image", "input_image", "inputImage", "output_image"}:
            images.append(image_part(part))
        elif isinstance(part, dict) and part.get("type") in {"input_audio", "inputAudio", "encrypted_content"}:
            continue
        elif isinstance(part, dict) and "text" in part:
            text.append(tool_text(part["text"]))
        else:
            text.append(tool_text(part))
    return tool_text("\n".join(text)), images


def image_part(part):
    """Keep embedded bytes only; the index validates the MIME type and byte budget."""
    source = part.get("source") or {}
    if isinstance(source, dict) and source.get("type") == "base64":
        url = f"data:{source.get('media_type')};base64,{source.get('data', '')}"
    elif "mimeType" in part and "data" in part:
        url = f"data:{part['mimeType']};base64,{part['data']}"
    else:
        url = part.get("image_url") or part.get("imageUrl")
    return {"type": "image", "image_url": url}
