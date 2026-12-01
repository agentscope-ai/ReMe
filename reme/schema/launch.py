"""Explicit launch inputs for managed HTTP processes."""

from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from ..utils.redaction import is_secret_field, redact_url

LAUNCH_ENV_FIELDS = {
    "LLM_API_KEY": "secret",
    "DASHSCOPE_API_KEY": "secret",
    "LLM_BASE_URL": "url",
    "REME_MODEL_NAME": "text",
    "REME_MODEL_EFFORT": "text",
}

MANAGEMENT_JOBS = frozenset({"get_launch_config", "restart_service"})


def _validate_cli_values(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if item and (LAUNCH_ENV_FIELDS.get(key) == "secret" or is_secret_field(key, item)):
                raise ValueError("Supply credentials through environment variables or the config file")
            _validate_cli_values(item)
    elif isinstance(value, list):
        for item in value:
            _validate_cli_values(item)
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
        _validate_cli_values(arguments)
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
