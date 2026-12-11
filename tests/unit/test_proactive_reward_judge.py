"""Judge tests with mocked AgentScope model (no network)."""

import asyncio

import pytest

from benchmark.proactive_runtime import judge as judge_lib
from benchmark.proactive_runtime.judge import JudgeClient, JudgeError
from benchmark.proactive_runtime.schema import RubricSpec

SPEC = RubricSpec(id="r1", check="检查", pass_when="满足", fail_when="不满足")


def payload(score=1, rid="r1", refs=None):
    return {
        "rubrics": [
            {
                "id": rid,
                "status": "scored",
                "score": score,
                "reason": "理由",
                "evidence_refs": refs or ["rollout:line:1"],
            }
        ],
        "recent_reminders": [],
        "decision_label": None,
    }


class FakeResponse:
    def __init__(self, content):
        self.content = content


def patch_model(monkeypatch, responses):
    calls = {"count": 0}

    async def fake_generate(self, messages, structured_model, **kwargs):
        index = calls["count"]
        calls["count"] += 1
        item = responses[min(index, len(responses) - 1)]
        if isinstance(item, BaseException):
            raise item
        return FakeResponse(item)

    monkeypatch.setattr(judge_lib.OpenAIChatModel, "generate_structured_output", fake_generate)
    return calls


@pytest.mark.anyio
async def test_judge_ok(monkeypatch):
    patch_model(monkeypatch, [payload()])
    client = JudgeClient({"api_key": "test"})
    result = await client.judge("timing", "说明", [SPEC], "证据")
    assert result.rubrics[0].score == 1
    await client.close()


@pytest.mark.anyio
async def test_judge_id_mismatch_and_bad_ref(monkeypatch):
    patch_model(monkeypatch, [payload(rid="wrong")])
    with pytest.raises(JudgeError):
        await JudgeClient({"api_key": "test"}).judge("m", "i", [SPEC], "u")
    patch_model(monkeypatch, [payload(refs=["不合法引用"])])
    with pytest.raises(JudgeError):
        await JudgeClient({"api_key": "test"}).judge("m", "i", [SPEC], "u")


@pytest.mark.anyio
async def test_judge_rejects_bool_and_scale(monkeypatch):
    patch_model(monkeypatch, [payload(score=True)])
    with pytest.raises(JudgeError):
        await JudgeClient({"api_key": "test"}).judge("m", "i", [SPEC], "u")
    patch_model(monkeypatch, [payload(score=3)])
    with pytest.raises(JudgeError):
        await JudgeClient({"api_key": "test"}).judge("m", "i", [SPEC], "u")


@pytest.mark.anyio
async def test_judge_retry_then_success_and_exhaustion(monkeypatch):
    calls = patch_model(monkeypatch, [ValueError("bad"), payload()])
    result = await JudgeClient({"api_key": "test", "max_retries": 2}).judge("m", "i", [SPEC], "u")
    assert result.rubrics[0].score == 1 and calls["count"] == 2
    patch_model(monkeypatch, [ValueError("bad")])
    with pytest.raises(JudgeError):
        await JudgeClient({"api_key": "test", "max_retries": 1}).judge("m", "i", [SPEC], "u")


@pytest.mark.anyio
async def test_judge_cancel_propagates(monkeypatch):
    patch_model(monkeypatch, [asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        await JudgeClient({"api_key": "test"}).judge("m", "i", [SPEC], "u")


def test_env_override(monkeypatch):
    monkeypatch.setenv("PRM_JUDGE_MODEL", "env-model")
    monkeypatch.setenv("PRM_JUDGE_BASE_URL", "http://localhost:9/v1")
    client = JudgeClient()
    assert client.config["model"] == "env-model"
    assert client.config["base_url"] == "http://localhost:9/v1"
    assert JudgeClient({"model": "explicit"}).config["model"] == "explicit"


def test_validate_result_ref_resolver():
    from benchmark.proactive_runtime.judge import validate_result
    from benchmark.proactive_runtime.schema import JudgeResult

    result = JudgeResult.model_validate(payload(refs=["before:daily/missing.md#L999"]))
    assert validate_result(result, [SPEC]) is result
    with pytest.raises(JudgeError):
        validate_result(result, [SPEC], ref_resolver=lambda ref: False)
    ok = JudgeResult.model_validate(payload(refs=["rollout:line:1"]))
    assert validate_result(ok, [SPEC], ref_resolver=lambda ref: True) is ok
