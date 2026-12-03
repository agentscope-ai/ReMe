"""Optional OpenAI-compatible LLM judge client (stdlib urllib, no extra deps)."""

import json
import os
import urllib.request


class JudgeError(RuntimeError):
    """Raised when the judge endpoint fails or keeps returning unusable replies."""


def _extract_json_object(text):
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise ValueError("unbalanced JSON object in reply")


def _parse_rubric_reply(text, dimensions):
    """Parse a reply into {"scores": {dim: float 0..5}, "reasons": {dim: str}}."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty judge reply")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = json.loads(_extract_json_object(text))
    if not isinstance(data, dict) or not isinstance(data.get("scores"), dict):
        raise ValueError("reply must be an object with a scores mapping")
    raw_scores = data["scores"]
    raw_reasons = data.get("reasons")
    raw_reasons = raw_reasons if isinstance(raw_reasons, dict) else {}
    scores, reasons = {}, {}
    for dimension in dimensions:
        value = raw_scores.get(dimension)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"missing or non-numeric score for {dimension!r}")
        if not 0 <= value <= 5:
            raise ValueError(f"score out of range for {dimension!r}: {value}")
        scores[dimension] = float(value)
        reason = raw_reasons.get(dimension)
        reasons[dimension] = reason if isinstance(reason, str) else ""
    return {"scores": scores, "reasons": reasons}


class JudgeClient:
    """Minimal chat-completions client for rubric judging with bounded retries."""

    def __init__(self, config=None):
        config = config or {}
        self.base_url = (
            config.get("base_url")
            or os.environ.get("PRM_JUDGE_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://127.0.0.1:8000/v1"
        ).rstrip("/")
        self.api_key = (
            config.get("api_key") or os.environ.get("PRM_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        )
        self.model = config.get("model") or os.environ.get("PRM_JUDGE_MODEL")
        if not self.model:
            raise JudgeError("judge model is required (config model or PRM_JUDGE_MODEL)")
        self.temperature = config.get("temperature", 0)
        self.timeout = config.get("timeout", 60)
        self.max_retries = config.get("max_retries", 2)

    @classmethod
    def from_config(cls, config):
        """From config."""
        return cls(config)

    def score_rubric(self, system, user, dimensions):
        """Score rubric."""
        dimensions = list(dimensions)
        instruction = (
            "Score these dimensions: " + ", ".join(dimensions) + ". "
            'Output only a JSON object {"scores": {dim: integer 0-5}, "reasons": {dim: short string}} '
            "with every dimension present in scores."
        )
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": f"{system}\n\n{instruction}"},
                {"role": "user", "content": user},
            ],
        }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        last_error = None
        for _attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                return _parse_rubric_reply(content, dimensions)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                last_error = exc
        raise JudgeError(f"judge failed after {self.max_retries + 1} attempts: {last_error}")
