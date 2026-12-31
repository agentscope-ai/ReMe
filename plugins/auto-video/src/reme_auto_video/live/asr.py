"""Transcribe a live window with DashScope's native audio API."""

import base64
import math
import wave
from io import BytesIO

import httpx


def _chunks(audio):
    # Balance chunks so a window just over the 150-second limit has no tiny tail.
    with wave.open(BytesIO(audio)) as source:
        rate = source.getframerate()
        frames = source.getnframes()
        parts = math.ceil(frames / (150 * rate))
        if parts <= 1:
            yield audio
            return
        for _ in range(parts):
            buffer = BytesIO()
            with wave.open(buffer, "wb") as chunk:
                chunk.setparams(source.getparams())
                chunk.writeframes(source.readframes(math.ceil(frames / parts)))
            yield buffer.getvalue()


async def transcribe(audio: bytes, *, api_key: str, base_url: str, model: str) -> dict:
    """Recognize a mono 16 kHz WAV, retaining usage across requests."""
    if not api_key:
        raise ValueError("DASHSCOPE_API_KEY is required for transcription")
    text, usage = [], {}
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=60) as client:
        for chunk in _chunks(audio):
            data = "data:audio/wav;base64," + base64.b64encode(chunk).decode("ascii")
            content = [{"type": "input_audio", "input_audio": {"data": data}}]
            response = await client.post(
                "services/aigc/multimodal-generation/generation",
                json={
                    "model": model,
                    "input": {"messages": [{"role": "user", "content": content}]},
                    "parameters": {"format": "wav", "sample_rate": "16000"},
                },
            )
            body = response.json()
            for key, value in (body.get("usage") or {}).items():
                if isinstance(value, (int, float)):
                    usage[key] = usage.get(key, 0) + value
            code = body.get("code")
            if code == "ASR_RESPONSE_HAVE_NO_WORDS" or (
                code == "CLIENT_ERROR" and "ASR_RESPONSE_HAVE_NO_WORDS" in body.get("message", "")
            ):
                continue
            response.raise_for_status()
            output = body["output"]
            text.append(output["text"] if "text" in output else output["sentence"]["text"])
    return {"status": "ok", "model": model, "text": "\n".join(text).strip(), "usage": usage}
