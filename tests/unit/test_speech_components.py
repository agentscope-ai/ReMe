"""Speech protocols, lifecycle, and the configured TTS-to-ASR Job chain."""

# pylint: disable=protected-access,redefined-outer-name

import asyncio
import base64
import json
from contextlib import aclosing

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from reme import Application
from reme.components.speech import dashscope_client as transport_module
from reme.components.speech.asr import BaseASR, DashScopeASR
from reme.components.speech.tts import BaseTTS, DashScopeTTS
from reme.config import resolve_app_config
from reme.core.registry import R
from reme.enumeration import ComponentEnum
from reme.schema import TTSResult


class EventStream(httpx.AsyncByteStream):
    """Supply SSE frames and expose response cleanup at the transport boundary."""

    def __init__(self, frames, *, wait=False):
        self.frames = frames
        self.wait = wait
        self.waiting = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        for frame in self.frames:
            yield frame.encode()
        if self.wait:
            self.waiting.set()
            await asyncio.Event().wait()

    async def aclose(self):
        """Record the transport's close operation."""
        self.closed = True


def event(audio=b"", *, done=False, usage=None, **body):
    """Encode the native speech synthesis event, including its terminal frame."""
    payload = {
        "request_id": "tts-request",
        "output": {"audio": {"data": base64.b64encode(audio).decode()}, "finish_reason": "stop" if done else "null"},
        **body,
    }
    if usage is not None:
        payload["usage"] = usage
    return "event: result\n: heartbeat\ndata: " + json.dumps(payload) + "\n\n"


@pytest.fixture
def provider(monkeypatch):
    """Use real HTTP clients with a bounded, in-process fake provider."""
    responses, requests, clients = [], [], []
    client_class = httpx.AsyncClient

    def handle(request):
        requests.append(request)
        assert responses, "Unexpected provider request"
        return responses.pop(0)

    def create_client(**kwargs):
        client = client_class(**kwargs, transport=httpx.MockTransport(handle))
        clients.append(client)
        return client

    monkeypatch.setattr(transport_module.httpx, "AsyncClient", create_client)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "speech-key")
    return responses, requests, clients


def sse_response(stream):
    """Return an SSE response backed by a cleanup-observable stream."""
    return httpx.Response(200, headers={"content-type": "text/event-stream;charset=UTF-8"}, stream=stream)


def test_abstract_contracts_and_builtin_registration():
    """Both capabilities require implementations and are discovered on import."""
    for base, concrete, kind in [
        (BaseASR, DashScopeASR, ComponentEnum.ASR),
        (BaseTTS, DashScopeTTS, ComponentEnum.TTS),
    ]:
        with pytest.raises(TypeError, match="abstract"):
            base()  # pylint: disable=abstract-class-instantiated
        assert R.get(kind, "dashscope") is concrete


@pytest.mark.asyncio
@pytest.mark.parametrize("component_class", [DashScopeASR, DashScopeTTS])
async def test_credentials_are_lazy_and_clients_follow_lifecycle(provider, monkeypatch, component_class):
    """Missing keys do not prevent startup, and closing releases each client."""
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    component = component_class()
    await component.start()
    client = component.transport.client
    try:
        with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
            if isinstance(component, BaseASR):
                await component.transcribe(b"audio")
            else:
                await component.synthesize("hello")
        assert not provider[1]
    finally:
        await component.close()
    assert client.is_closed
    assert component.transport.client is None
    await component.close()
    await component.start()
    assert component.transport.client is not client
    await component.close()
    assert len(provider[2]) == 2


@pytest.mark.parametrize("options", [{"timeout": 0}, {"timeout": float("inf")}, {"base_url": ""}])
def test_invalid_transport_options_fail_locally(options):
    """Invalid timeouts and missing endpoints fail before any client exists."""
    with pytest.raises(ValidationError):
        DashScopeASR(**options)


@pytest.mark.asyncio
async def test_asr_native_payload_and_provider_metadata(provider):
    """Preserve transcription alignment while isolating provider authentication."""
    responses, requests, _ = provider
    raw = {
        "output": {"text": "Hello", "sentence": {"words": [{"text": "Hello", "begin_time": 10}]}},
        "request_id": "asr-request",
        "usage": {"input_tokens": 12},
    }
    responses.append(httpx.Response(200, json=raw))
    component = DashScopeASR(
        api_key="custom-key",
        base_url="https://workspace.example/api/v1/",
        parameters={"keep_dialect": True},
    )
    try:
        result = await component.transcribe(b"mp3-data", audio_format="mp3", sample_rate=22050, language_hints=["en"])
        assert result.text == "Hello"
        assert result.raw == raw
        assert result.usage == {"input_tokens": 12}
        assert result.request_id == "asr-request"
        request = requests[0]
        assert str(request.url) == "https://workspace.example/api/v1/services/aigc/multimodal-generation/generation"
        assert request.headers["authorization"] == "Bearer custom-key"
        body = json.loads(request.content)
        assert body["parameters"] == {
            "format": "mp3",
            "sample_rate": "22050",
            "keep_dialect": True,
            "language_hints": ["en"],
        }
        assert body["input"]["messages"][0]["content"] == [
            {
                "type": "input_audio",
                "input_audio": {"data": "data:audio/mpeg;base64," + base64.b64encode(b"mp3-data").decode()},
            },
        ]
    finally:
        await component.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "audio,options",
    [
        (b"", {}),
        ("bad", {}),
        (b"x", {"audio_format": "invalid"}),
        (b"x", {"sample_rate": 0}),
        (b"x", {"sample_rate": True}),
        (b"x", {"sample_rate": 1.5}),
    ],
)
async def test_asr_rejects_invalid_audio_before_request(provider, audio, options):
    """Reject invalid binary inputs and audio descriptions without provider calls."""
    component = DashScopeASR()
    with pytest.raises(ValueError):
        await component.transcribe(audio, **options)
    assert component.transport.client is None
    assert not provider[1]


@pytest.mark.asyncio
async def test_tts_fragments_completion_and_synthesize_share_contract(provider):
    """Streaming and collected results contain exactly the same encoded bytes."""
    frames = [event(b"first"), event(b"second", usage={"characters": 5}), event(done=True)]
    streams = [EventStream(frames), EventStream(frames)]
    provider[0].extend(sse_response(stream) for stream in streams)
    component = DashScopeTTS(voice="custom-voice", parameters={"rate": 1.2})
    try:
        chunks = [chunk async for chunk in component.stream("hello")]
        assert [chunk.audio for chunk in chunks] == [b"first", b"second", b""]
        assert [chunk.is_last for chunk in chunks] == [False, False, True]
        result = await component.synthesize("hello")
        assert result.audio == b"firstsecond"
        assert result.is_last
        assert result.usage == {"characters": 5}
        assert result.request_id == "tts-request"
        body = json.loads(provider[1][0].content)
        assert body == {
            "model": "qwen-audio-3.1-tts-plus",
            "input": {"voice": "custom-voice", "text": "hello", "format": "mp3", "sample_rate": 22050, "rate": 1.2},
        }
        assert all(stream.closed for stream in streams)
    finally:
        await component.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", ["", "data: [DONE]\n\n"])
async def test_truncated_tts_is_not_a_success(provider, tail):
    """Transport EOF or DONE cannot turn a partial recording into a success."""
    stream = EventStream([event(b"partial"), tail])
    provider[0].append(sse_response(stream))
    component = DashScopeTTS()
    try:
        with pytest.raises(RuntimeError, match="without completion"):
            await component.synthesize("hello")
        assert stream.closed
    finally:
        await component.close()


@pytest.mark.asyncio
async def test_early_stream_close_releases_http_response(provider):
    """A consumer may stop playback without leaving a provider response open."""
    stream = EventStream([event(b"first")], wait=True)
    provider[0].append(sse_response(stream))
    component = DashScopeTTS()
    try:
        async with aclosing(component.stream("hello")) as chunks:
            assert (await anext(chunks)).audio == b"first"
        assert stream.closed
    finally:
        await component.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_timeout_and_cancellation_close_response(provider, cancel):
    """Bound stalled provider reads and propagate cancellation after cleanup."""
    stream = EventStream([event(b"first")], wait=True)
    provider[0].append(sse_response(stream))
    component = DashScopeTTS(timeout=10 if cancel else 0.01)
    task = asyncio.create_task(component.synthesize("hello"))
    try:
        await asyncio.wait_for(stream.waiting.wait(), 1)
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await task
        assert stream.closed
    finally:
        await component.close()


@pytest.mark.asyncio
async def test_tts_read_timeout_excludes_consumer_playback(provider):
    """A slow audio consumer cannot cancel itself through the provider timeout."""
    stream = EventStream([event(b"first"), event(b"second", done=True)])
    provider[0].append(sse_response(stream))
    component = DashScopeTTS(timeout=0.01)
    try:
        async with aclosing(component.stream("hello")) as chunks:
            assert (await anext(chunks)).audio == b"first"
            await asyncio.sleep(0.03)
            last = await anext(chunks)
            assert last.audio == b"second" and last.is_last
        assert stream.closed
    finally:
        await component.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["http", "json", "sse", "bad_audio", "empty", "missing_text"])
async def test_provider_errors_are_not_empty_successes(provider, mode):
    """Surface HTTP, JSON, SSE, malformed audio, and missing output failures."""
    component = DashScopeTTS()
    if mode == "http":
        response, error = httpx.Response(401, json={"message": "Unauthorized"}), httpx.HTTPStatusError
    elif mode == "json":
        response, error = (
            httpx.Response(200, json={"code": "InvalidModel", "message": "unknown", "request_id": "error-id"}),
            RuntimeError,
        )
    elif mode == "sse":
        response, error = sse_response(EventStream([event(code="InvalidModel", message="unknown")])), RuntimeError
    elif mode == "bad_audio":
        response, error = sse_response(EventStream([event(output={"audio": {"data": "%%%"}})])), ValueError
    elif mode == "empty":
        response, error = sse_response(EventStream([event(done=True)])), RuntimeError
    else:
        component = DashScopeASR()
        response, error = httpx.Response(200, json={"output": {}}), RuntimeError
    provider[0].append(response)
    try:
        with pytest.raises(error):
            if isinstance(component, BaseASR):
                await component.transcribe(b"audio")
            else:
                await component.synthesize("hello")
    finally:
        await component.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("component_class", [DashScopeASR, DashScopeTTS])
async def test_http_errors_preserve_provider_reason(provider, component_class):
    """ASR and streamed TTS failures must explain a provider's rejected input."""
    provider[0].append(
        httpx.Response(
            400,
            json={
                "code": "InvalidParameter",
                "message": "No valid speech detected",
                "request_id": "speech-request",
            },
        ),
    )
    component = component_class()
    try:
        with pytest.raises(httpx.HTTPStatusError, match="InvalidParameter: No valid speech detected: speech-request"):
            if isinstance(component, BaseASR):
                await component.transcribe(b"audio")
            else:
                await component.synthesize("hello")
    finally:
        await component.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,code,message",
    [
        (400, "CLIENT_ERROR", "ASR_RESPONSE_HAVE_NO_WORDS"),
        (400, "ASR_RESPONSE_HAVE_NO_WORDS", "No words"),
        (200, "ASR_RESPONSE_HAVE_NO_WORDS", "No words"),
    ],
)
async def test_asr_empty_recognition_is_a_result(provider, status, code, message):
    """A provider's no-words response preserves diagnostics without failing the Job."""
    body = {
        "code": code,
        "message": message,
        "request_id": "empty-request",
        "usage": {"input_tokens": 2},
    }
    provider[0].append(httpx.Response(status, json=body))
    component = DashScopeASR()
    try:
        result = await component.transcribe(b"audio")
        assert result.text == ""
        assert result.request_id == "empty-request"
        assert result.usage == {"input_tokens": 2}
        assert result.raw == body
    finally:
        await component.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,code,message",
    [
        (400, "CLIENT_ERROR", "Invalid audio format"),
        (400, "CLIENT_ERROR", "NOT_ASR_RESPONSE_HAVE_NO_WORDS"),
        (400, "InvalidParameter", "ASR_RESPONSE_HAVE_NO_WORDS"),
        (401, "CLIENT_ERROR", "ASR_RESPONSE_HAVE_NO_WORDS"),
        (500, "CLIENT_ERROR", "ASR_RESPONSE_HAVE_NO_WORDS"),
    ],
)
async def test_asr_does_not_suppress_other_provider_errors(provider, status, code, message):
    """Empty-recognition handling must not hide authentication or service failures."""
    provider[0].append(httpx.Response(status, json={"code": code, "message": message}))
    component = DashScopeASR()
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await component.transcribe(b"audio")
    finally:
        await component.close()


@pytest.mark.asyncio
async def test_speech_jobs_roundtrip_and_independent_calls(provider, tmp_path):
    """Load real Job definitions and pass generated bytes across fresh Steps."""
    config = resolve_app_config(config="default", log_config=False)
    jobs = {name: {**config["jobs"][name], "enabled": True} for name in ("tts", "asr")}
    app = Application(
        workspace_dir=str(tmp_path),
        components={name: config["components"][name] for name in ["asr", "tts"]},
        jobs=jobs,
        service={"backend": "cli"},
        enable_logo=False,
        log_to_file=False,
    )
    await app.start()
    try:
        provider[0].extend(
            [
                sse_response(EventStream([event(b"generated-audio"), event(done=True)])),
                httpx.Response(200, json={"output": {"text": "Hello world"}, "request_id": "recognized"}),
            ],
        )
        audio = await app.run_job("tts", text="Hello world")
        assert audio.success and audio.metadata["tts"]["size_bytes"] == len(b"generated-audio")
        response = await app.run_job("asr", audio=audio.answer["audio"], audio_format=audio.answer["format"])
        assert response.success, response.answer
        assert response.answer == "Hello world"
        assert response.metadata["asr"]["request_id"] == "recognized"
        body = json.loads(provider[1][-1].content)
        assert body["parameters"] == {"format": "mp3"}
        data = body["input"]["messages"][0]["content"][0]["input_audio"]["data"]
        assert base64.b64decode(data.split(",", 1)[1]) == b"generated-audio"
        provider[0].append(sse_response(EventStream([event(b"single"), event(done=True)])))
        response = await app.run_job("tts", text="hello")
        assert response.success
        assert base64.b64decode(response.answer["audio"]) == b"single"
        provider[0].append(httpx.Response(200, json={"output": {"text": "standalone"}}))
        response = await app.run_job("asr", audio=base64.b64encode(b"recorded").decode(), audio_format="wav")
        assert response.success
        assert response.answer == "standalone"
        provider[0].append(
            httpx.Response(
                400,
                json={
                    "code": "CLIENT_ERROR",
                    "message": "ASR_RESPONSE_HAVE_NO_WORDS",
                    "request_id": "empty-request",
                },
            ),
        )
        response = await app.run_job("asr", audio=base64.b64encode(b"silent").decode(), audio_format="wav")
        assert response.success
        assert response.answer == ""
        assert response.metadata["asr"]["request_id"] == "empty-request"
        response = await app.run_job("asr", audio="%%%")
        assert not response.success
    finally:
        await app.close()
    assert all(client.is_closed for client in provider[2])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks,error",
    [
        ([(b"first", False), (b"second", True), (b"ignored", True)], None),
        ([(b"partial", False)], "without completion"),
        ([(b"", True)], "without audio"),
        ([], "without completion"),
    ],
)
async def test_base_tts_collects_and_closes_any_backend(chunks, error):
    """The base enforces completion and cleanup independently of DashScope."""

    class MemoryTTS(BaseTTS):
        """Supply encoded fragments without a provider or network client."""

        closed = False

        # pylint: disable=invalid-overridden-method
        async def stream(self, text, **kwargs):
            """Check forwarded input and yield test audio without a provider."""
            assert text == "hello" and not kwargs
            try:
                for audio, done in chunks:
                    yield TTSResult(audio=audio, format="mp3", sample_rate=22050, model="memory", is_last=done)
            finally:
                self.closed = True

    component = MemoryTTS()
    if error:
        with pytest.raises(RuntimeError, match=error):
            await component.synthesize("hello")
    else:
        result = await component.synthesize("hello")
        assert result.audio == b"firstsecond"
        assert result.is_last
    assert component.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [None, "asr", "tts"])
async def test_speech_is_opt_in(enabled, tmp_path):
    """Studio advertises only the speech jobs explicitly enabled at launch."""
    config = resolve_app_config(
        config="default",
        jobs={enabled: {"enabled": True}} if enabled else {},
        _environment={},
        log_config=False,
    )
    app = Application(
        workspace_dir=str(tmp_path),
        components={name: config["components"][name] for name in ("asr", "tts")},
        jobs={name: config["jobs"][name] for name in ("asr", "tts", "service_info")},
        service={"backend": "http", "mcp_enabled": False},
        log_to_file=False,
    )
    async with app:
        service = app.context.service
        service.build_service(app)
        service.add_jobs(app)
        async with AsyncClient(transport=ASGITransport(app=service.service), base_url="http://localhost") as client:
            info = (await client.post("/service_info", json={"fields": ["jobs", "speech_revision"]})).json()["answer"]
            paths = service.service.openapi()["paths"]
            for name in ("asr", "tts"):
                assert (name in info["jobs"]) is (name == enabled)
                assert (f"/{name}" in paths) == (name == enabled)


@pytest.mark.asyncio
async def test_http_speech_contract_for_desktop(provider, tmp_path, monkeypatch, capsys):
    """Desktop receives JSON audio, plain transcription and redacted capabilities."""
    config = resolve_app_config(
        config="default",
        jobs={"asr": {"enabled": True}, "tts": {"enabled": True}},
        log_config=False,
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REME_DISABLE_LOGURU", raising=False)
    app = Application(
        workspace_dir=str(tmp_path),
        components={name: config["components"][name] for name in ["asr", "tts"]},
        jobs={name: config["jobs"][name] for name in ["asr", "tts", "service_info"]},
        service={"backend": "http", "mcp_enabled": False, "web_enabled": False},
        enable_logo=False,
    )
    async with app:
        service = app.context.service
        service.build_service(app)
        service.add_jobs(app)
        async with AsyncClient(transport=ASGITransport(app=service.service), base_url="http://localhost") as client:
            payload = (await client.post("/service_info", json={"fields": ["jobs", "speech_revision"]})).json()[
                "answer"
            ]
            assert payload["speech_revision"]
            assert payload["jobs"] == ["asr", "service_info", "tts"]
            assert "components" not in payload and "api_key" not in str(payload)

            provider[0].append(sse_response(EventStream([event(b"encoded-audio"), event(done=True)])))
            response = await client.post("/tts", json={"text": "hello"})
            assert response.status_code == 200
            payload = response.json()
            assert payload["success"]
            audio = payload["answer"]
            assert audio["format"] == "mp3"
            assert audio["sample_rate"] == 22050
            assert audio["is_last"] is True
            assert base64.b64decode(audio["audio"]) == b"encoded-audio"

            provider[0].append(httpx.Response(200, json={"output": {"text": "hello"}}))
            response = await client.post(
                "/asr",
                json={"audio": audio["audio"], "audio_format": audio["format"]},
            )
            assert response.status_code == 200
            assert response.json()["answer"] == "hello"
            assert response.json()["success"]
            response = await client.post("/asr", json={"audio": "%%%"})
            assert response.json()["success"] is False

            provider[0].append(
                httpx.Response(
                    401,
                    json={"code": "InvalidApiKey", "message": "API-key is blocked", "request_id": "tts-401"},
                ),
            )
            response = await client.post("/tts", json={"text": "private-transcript-content"})
            assert response.status_code == 200
            payload = response.json()
            assert not payload["success"]
            assert payload["metadata"]["reme.job_error"]["status_code"] == 401
            assert "InvalidApiKey: API-key is blocked: tts-401" in payload["answer"]

    run_log = next((tmp_path / "logs").glob("*.log")).read_text(encoding="utf-8")
    for log in (capsys.readouterr().out, run_log):
        assert (
            "Job 'tts' failed: HTTPStatusError: DashScope HTTP 401: InvalidApiKey: API-key is blocked: tts-401" in log
        )
        assert "Traceback (most recent call last):" in log and "HTTPStatusError" in log
        assert "private-transcript-content" not in log and "speech-key" not in log
    assert all(client.is_closed for client in provider[2])
