"""Opt-in provider tests for native tools and cold recovery of ReMe threads."""

import os
import secrets
from pathlib import Path

import pytest

from reme import Application
from reme.config import parse_env_file, resolve_app_config


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["agentscope", "claude_code", "codex"])
@pytest.mark.skipif(os.getenv("REME_LIVE_AGENTS") != "1", reason="requires configured model providers")
async def test_tool_reads_and_cold_session_resume(tmp_path, backend):
    env_file = Path(__file__).resolve().parents[2] / ".env"
    env = {**(parse_env_file(env_file) if env_file.exists() else {}), **os.environ}
    config = resolve_app_config(
        config="studio",
        workspace_dir=str(tmp_path),
        log_config=False,
        log_to_console=False,
        log_to_file=False,
    )
    config["jobs"]["shell"]["steps"][0].update(commands=["cat"], write_paths=[])
    components = config["components"]
    wrapper_options = {"backend": backend}
    if backend == "claude_code":
        wrapper_options.update(
            api_key=env["CC_LLM_API_KEY"],
            base_url=env["CC_LLM_BASE_URL"],
            model=env.get("CC_MODEL_NAME") or "qwen3.7-plus",
            permission_mode="bypassPermissions",
            thinking={"type": "disabled"},
        )
    elif backend == "codex":
        wrapper_options.update(model=env.get("CODEX_MODEL_NAME") or "qwen4-35b-a3b", sandbox="read-only")
        components["codex_app_server"] = {
            "default": {
                "backend": "sdk",
                "auth_mode": "api_key",
                "api_key": env["LLM_API_KEY"],
                "base_url": env["LLM_BASE_URL"],
            }
        }
    else:
        provider = components["as_llm"]["default"]
        provider.update(
            model=env.get("LLM_MODEL_NAME") or "qwen3.7-plus",
            credential={"api_key": env["LLM_API_KEY"], "base_url": env["LLM_BASE_URL"]},
        )
    components["agent_wrapper"] = {"default": wrapper_options}
    file = tmp_path / "daily" / "proof.txt"
    session_id = None
    for _ in range(2):
        async with Application(**config) as app:
            marker = secrets.token_hex(10)
            file.write_text(marker, encoding="utf-8")
            wrapper = app.context.components["agent_wrapper"]["default"]
            kwargs = {"resume": session_id} if session_id else {"job_tools": ["shell"]}
            reply = await wrapper.reply(
                "Call reme_shell with cmd='cat remefs://daily/proof.txt'. Reply with the exact contents.", **kwargs
            )
            assert reply["status"] == "completed" and marker in reply["result"]
            assert app.context.history.get_job_count("shell") >= 1
            if session_id:
                assert reply["session_id"] == session_id
                assert await wrapper.session_exists(session_id)
            session_id = reply["session_id"]
