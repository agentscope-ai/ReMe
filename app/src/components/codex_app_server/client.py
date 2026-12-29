"""Configure and connect the native Codex SDK client."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openai_codex import AsyncCodex, CodexConfig


def client_config(settings, paths, session_path: Path, environment: dict[str, str]) -> CodexConfig:
    from openai_codex import CodexConfig

    environment["CODEX_HOME"] = str(session_path)
    # Release idle native threads promptly while retaining their durable history.
    overrides = ["thread_unload_delay_secs=0", *settings.config_overrides]
    api_login = settings.auth_mode != "oauth" and bool(settings.api_key)
    if settings.auth_mode == "api_key" and not api_login:
        raise ValueError("auth_mode='api_key' requires a non-empty API key")
    session_path.mkdir(parents=True, exist_ok=True)
    if settings.model_catalog is not None:
        if any(option.partition("=")[0].strip() == "model_catalog_json" for option in overrides):
            raise ValueError("Configure either model_catalog or config_overrides.model_catalog_json, not both")
        catalog_path = session_path / f"{paths.app_name}-model-catalog.json"
        catalog_path.write_text(json.dumps(settings.model_catalog, ensure_ascii=False), encoding="utf-8")
        overrides.append(f"model_catalog_json={json.dumps(str(catalog_path))}")
    if api_login and not any(option.partition("=")[0].strip() == "cli_auth_credentials_store" for option in overrides):
        overrides.append('cli_auth_credentials_store="ephemeral"')
    if api_login and settings.base_url:
        # Custom endpoints must not inherit the built-in OpenAI provider's WebSocket capability.
        provider = paths.app_name
        overrides = [
            f'model_provider="{provider}"',
            f'model_providers.{provider}.name="{provider} API"',
            f"model_providers.{provider}.base_url={json.dumps(settings.base_url)}",
            f'model_providers.{provider}.wire_api="responses"',
            f"model_providers.{provider}.requires_openai_auth=true",
            f"model_providers.{provider}.supports_websockets={json.dumps(settings.supports_websockets)}",
            *overrides,
        ]
    overrides.append(f"forced_login_method={json.dumps('api' if api_login else 'chatgpt')}")
    cwd = Path(settings.cwd).expanduser() if settings.cwd else paths.workspace
    if not cwd.is_absolute():
        cwd = paths.workspace / cwd
    return CodexConfig(
        codex_bin=settings.codex_bin,
        config_overrides=tuple(overrides),
        cwd=str(cwd),
        env=environment,
        client_name=paths.app_name,
        client_title=paths.app_name,
        experimental_api=settings.experimental_api,
    )


async def connect(config: CodexConfig, settings, attach_tools) -> AsyncCodex:
    """Authenticate a new client before publishing it to waiting threads."""
    from openai_codex import AsyncCodex

    codex = AsyncCodex(config)
    try:
        attach_tools(codex)
        if settings.auth_mode != "oauth" and settings.api_key:
            await codex.login_api_key(settings.api_key)
        elif (await codex.account()).account is None:
            home = (config.env or {}).get("CODEX_HOME", "<default>")
            raise RuntimeError(f"No ChatGPT OAuth login found in CODEX_HOME: {home}")
    except BaseException:
        await codex.close()
        raise
    return codex
