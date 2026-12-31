"""In-process Job lookup and streaming results."""

import sys

import pytest
from reme_app import Application, BaseStep, FlowError, __version__, register
from reme_app.core import Caller


@pytest.mark.parametrize(
    "name, params, expected",
    [
        pytest.param("missing", {}, "not_found", id="unknown"),
        pytest.param("version", {}, "not_found", id="disabled"),
        pytest.param("manage_jobs", {"action": "list"}, "not_found", id="hidden"),
        pytest.param("health_check", {"unexpected": True}, "invalid_request", id="invalid"),
        pytest.param("health_check", {}, None, id="success"),
    ],
)
async def test_stream_result_matches_call(tmp_path, name, params, expected):
    async with Application(
        workspace={"root": str(tmp_path)},
        jobs={"version": {"enabled": False}},
        scope=Caller("review", protocol="http"),
    ) as app:
        result = await app.call(name, **params)
        assert result.success is (expected is None)
        assert result.metadata.get("error", {}).get("code") == expected
        events = [event async for event in app.stream(name, **params)]
        assert [event.event for event in events] == ["done"]
        final = events[0].data
        assert final.success == result.success
        assert final.answer == result.answer
        assert final.metadata.get("error") == result.metadata.get("error")


async def test_not_started_is_a_lifecycle_error(tmp_path):
    app = Application(workspace={"root": str(tmp_path)})
    with pytest.raises(FlowError) as call_error:
        await app.call("version")
    with pytest.raises(FlowError) as stream_error:
        app.stream("version")
    assert call_error.value.code == stream_error.value.code == "not_started"


async def test_version_job_reports_framework_version():
    async with Application() as app:
        response = await app.call("version")
        assert response.answer == response.metadata["framework_version"] == __version__


@register("caller")
class CallerStep(BaseStep):
    async def execute(self, ctx):
        return ctx.caller.subject, ctx.caller.protocol


@register("bridge")
class Bridge(BaseStep):
    async def execute(self, ctx):
        if ctx.app.streaming:
            return [chunk.data.answer async for chunk in ctx.app.target.stream("version")]
        return (await ctx.app.target.call("version")).answer


class Host(Application):
    backends = (sys.modules[__name__],)


async def test_step_sees_the_invocation_caller():
    scope = Caller("reader", protocol="http")
    async with Host(scope=scope, jobs={"caller": {"steps": [{"backend": "caller"}]}}) as app:
        assert (await app.call("caller")).answer == ("reader", "http")


@pytest.mark.parametrize("streaming", [True, False])
async def test_nested_jobs_cannot_switch_applications(streaming):

    async with Host(jobs={"bridge": {"steps": [{"backend": "bridge"}]}}) as app, Application() as other:
        app.streaming = streaming
        app.target = other
        response = await app.call("bridge")
        assert not response.success
        assert response.metadata["error"]["code"] == "forbidden"
        app.target = app
        assert (await app.call("bridge")).answer == ([__version__] if streaming else __version__)
        assert (await other.call("version")).success


@register("bad_result")
class BadResult(BaseStep):
    async def execute(self, ctx):
        mode = ctx.app.mode
        if mode == "failure":
            ctx.metadata["debug"] = object()
            raise FlowError("unavailable")
        if mode == "stream":
            await ctx.emit(object())
            return
        return object()


@pytest.mark.parametrize(
    "mode, expected", [("failure", "unavailable"), ("return", "invalid_result"), ("stream", "invalid_result")]
)
async def test_bad_output_still_has_one_serializable_terminal_result(mode, expected):
    async with Host(jobs={"check": {"steps": [{"backend": "bad_result"}]}}) as app:
        app.mode = mode
        events = [event async for event in app.stream("check")]
        assert [event.event for event in events] == ["done"]
        events[0].model_dump_json()
        responses = [events[0].data]
        if mode != "stream":
            responses.append(await app.call("check"))
        for response in responses:
            assert not response.success
            assert response.metadata["error"]["code"] == expected
            assert "execution_id" in response.metadata
            assert "debug" not in response.metadata
            response.model_dump_json()
