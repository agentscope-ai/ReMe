"""Internally fixed AgentScope OpenAI judge with common structured output.

Config defaults live here and can be overridden by environment variables
(PLAN §6, decision 2026-12-09): PRM_JUDGE_MODEL / PRM_JUDGE_BASE_URL /
PRM_JUDGE_API_KEY (fallback DASHSCOPE_API_KEY). Single provider only.
"""

import asyncio
import os
import re
from pathlib import Path

from agentscope.credential import OpenAICredential
from agentscope.message import Msg
from agentscope.model import OpenAIChatModel

from .schema import JudgeResult, RubricSpec

DEFAULT_MODEL = "qwen4-max"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_TEMPERATURE = 0
DEFAULT_TIMEOUT = 60
DEFAULT_MAX_RETRIES = 2

_COMMON_PROMPT = Path(__file__).resolve().parent / "prompts/common.md"
_REF = re.compile(r"^(rollout:line:\d+|(before|after|sources):[^\s]+)$")


class JudgeError(RuntimeError):
    """Judge call failed or returned an invalid structure after retries."""


def _config(overrides=None):
    overrides = overrides or {}
    return {
        "model": overrides.get("model") or os.environ.get("PRM_JUDGE_MODEL") or DEFAULT_MODEL,
        "base_url": overrides.get("base_url") or os.environ.get("PRM_JUDGE_BASE_URL") or DEFAULT_BASE_URL,
        "api_key": overrides.get("api_key")
        or os.environ.get("PRM_JUDGE_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or "",
        "temperature": overrides.get("temperature", DEFAULT_TEMPERATURE),
        "timeout": overrides.get("timeout", DEFAULT_TIMEOUT),
        "max_retries": overrides.get("max_retries", DEFAULT_MAX_RETRIES),
    }


def _rubric_table(rubrics):
    lines = ["| id | 检查内容 | 得 1 | 得 0 | 适用条件 | weight |", "|---|---|---|---|---|---|"]
    for spec in rubrics:
        applicability = spec.applicable_when or "默认适用"
        lines.append(
            f"| {spec.id} | {spec.check} | {spec.pass_when} | {spec.fail_when} | {applicability} | {spec.weight} |"
        )
    return "\n".join(lines)


def validate_result(result, rubrics, ref_resolver=None):
    expected = [spec.id for spec in rubrics]
    got = [item.id for item in result.rubrics]
    if sorted(got) != sorted(expected):
        raise JudgeError(f"rubric ids mismatch: expected {expected}, got {got}")
    for item in result.rubrics:
        for ref in item.evidence_refs:
            if not _REF.match(ref):
                raise JudgeError(f"invalid evidence ref: {ref!r}")
            if ref_resolver is not None and not ref_resolver(ref):
                raise JudgeError(f"evidence ref not locatable: {ref!r}")
    return result


class JudgeClient:
    """One client per evaluate call; caller closes it via close()."""

    def __init__(self, config=None):
        self.config = _config(config)
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            credential = OpenAICredential(api_key=self.config["api_key"], base_url=self.config["base_url"])
            self._model = OpenAIChatModel(
                credential=credential,
                model=self.config["model"],
                parameters=OpenAIChatModel.Parameters(temperature=self.config["temperature"]),
                stream=False,
                max_retries=1,
                client_kwargs={"timeout": self.config["timeout"]},
            )
        return self._model

    async def judge(
        self, metric: str, instructions: str, rubrics: list[RubricSpec], user: str, ref_resolver=None
    ) -> JudgeResult:
        system = (
            _COMMON_PROMPT.read_text(encoding="utf-8")
            + f"\n\n# 当前维度：{metric}\n{instructions}\n\n# rubrics\n{_rubric_table(rubrics)}"
        )
        messages = [
            Msg(name="system", role="system", content=[{"type": "text", "text": system}]),
            Msg(name="user", role="user", content=[{"type": "text", "text": user}]),
        ]
        model = self._ensure_model()
        last_error = None
        for _attempt in range(self.config["max_retries"] + 1):
            try:
                response = await model.generate_structured_output(messages=messages, structured_model=JudgeResult)
                content = response.content
                result = content if isinstance(content, JudgeResult) else JudgeResult.model_validate(content)
                return validate_result(result, rubrics, ref_resolver)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_error = exc
        raise JudgeError(f"judge failed after retries: {last_error}") from last_error

    async def close(self):
        model, self._model = self._model, None
        client = getattr(model, "client", None)
        closer = getattr(client, "close", None)
        if closer is not None:
            result = closer()
            if asyncio.iscoroutine(result):
                await result
