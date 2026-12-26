"""Explicit launch inputs for managed HTTP processes."""

from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

LAUNCH_ENV_FIELDS = {
    "LLM_API_KEY": "secret",
    "CC_LLM_API_KEY": "secret",
    "DASHSCOPE_API_KEY": "secret",
    "LLM_BASE_URL": "url",
    "CC_LLM_BASE_URL": "url",
    "LLM_MODEL_NAME": "text",
    "REME_MODEL_EFFORT": "text",
}


def validate_public_values(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if item and (LAUNCH_ENV_FIELDS.get(key) == "secret" or is_secret_field(key, item)):
                raise ValueError("Supply credentials through environment variables or the config file")
            validate_public_values(item)
    elif isinstance(value, list):
        for item in value:
            validate_public_values(item)
    elif isinstance(value, str) and redact_url(value) != value:
        raise ValueError("Supply credential-bearing URLs through the config file")


def is_public_url(value: str) -> bool:
    """A public URL field can be echoed only when it has no embedded credentials."""
    try:
        url = urlsplit(value)
        return (
            url.scheme in {"http", "https"}
            and bool(url.hostname)
            and url.port != 0
            and url.username is None
            and url.password is None
            and not any(character.isspace() or character in "?#" for character in value)
        )
    except ValueError:
        return False


class LaunchRejected(ValueError):
    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code = status_code


class KeepSecret(BaseModel):
    """Reuse a secret override held by this running instance."""

    model_config = ConfigDict(extra="forbid")
    keep: Literal[True]

    @field_validator("keep", mode="before")
    @classmethod
    def require_true(cls, value):
        """Accept the JSON boolean true as the only keep marker."""
        if value is not True:
            raise ValueError("keep must be true")
        return value


class LaunchArgs(BaseModel):
    """Complete explicit inputs. Empty mappings restore the cold-start defaults."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    cli_args: dict = Field(repr=False)
    env: dict[str, StrictStr | KeepSecret] = Field(repr=False)

    @field_validator("cli_args")
    @classmethod
    def check_arguments(cls, arguments: dict) -> dict:
        """Protect the HTTP launch boundary and keep credentials out of the returned CLI arguments."""
        if any(key.startswith("_") or key in {"environment", "job", "log_config"} for key in arguments):
            raise ValueError("Use an HTTP service config and the dedicated env field")
        if "config" in arguments and not isinstance(arguments["config"], str):
            raise ValueError("config must select a preset or file")
        validate_public_values(arguments)
        return arguments

    def resolve_env(self, current: dict[str, str]) -> dict[str, str]:
        """Resolve masked references against the running launch, dropping omitted overrides."""
        result = {}
        for name, value in self.env.items():
            kind = LAUNCH_ENV_FIELDS.get(name)
            if kind is None:
                raise ValueError(f"Environment variable is not editable: {name}")
            if isinstance(value, KeepSecret):
                if kind != "secret" or name not in current:
                    raise ValueError(f"No current secret override for {name}")
                value = current[name]
            if "\0" in value:
                raise ValueError(f"Invalid environment value for {name}")
            if kind == "url" and value and not is_public_url(value):
                raise ValueError(f"{name} must be a public URL without credentials, query or fragment")
            result[name] = value
        return result


class RestartRequest(LaunchArgs):
    """An optional precondition applies to this restart only."""

    expected_run_id: StrictStr | None = Field(default=None, description="Current worker ID from health_check")


_SECRET_KEYS = {
    "api_key",
    "app_secret",
    "authorization",
    "cookie",
    "password",
    "private_key",
    "proxy_authorization",
    "secret",
    "set_cookie",
    "token",
}
_SECRET_SUFFIXES = ("_access_key", "_api_key", "_password", "_private_key", "_secret", "_token")


def is_secret_field(key: str, value: Any) -> bool:
    """Recognize credential fields including conventional environment and header names."""
    name = key.lower().replace("-", "_")
    return (
        name in _SECRET_KEYS
        or name.endswith(_SECRET_SUFFIXES)
        or (name == "credential" and not isinstance(value, (dict, list)))
    )


def redact_url(value: str) -> str:
    """Redact credentials embedded in an HTTP-style URL."""
    if "://" not in value:
        return value
    try:
        parsed = urlsplit(value)
        if not parsed.scheme or not parsed.netloc:
            return value

        netloc = parsed.netloc
        if parsed.username is not None:
            host = parsed.hostname or ""
            if ":" in host:
                host = f"[{host}]"
            if parsed.port is not None:
                host = f"{host}:{parsed.port}"
            userinfo = f"{parsed.username}:***" if parsed.password is not None else "***"
            netloc = f"{userinfo}@{host}"

        pairs = parse_qsl(parsed.query, keep_blank_values=True)
        sensitive_query = any(is_secret_field(key, item) for key, item in pairs)
        if netloc == parsed.netloc and not sensitive_query:
            return value
        query = urlencode([(key, "***" if is_secret_field(key, item) else item) for key, item in pairs])
        return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))
    except ValueError:
        return "***"
