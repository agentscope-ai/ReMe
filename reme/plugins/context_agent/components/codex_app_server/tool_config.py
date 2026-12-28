"""Per-thread Codex tool selection, independent of the shared app-server defaults."""

import asyncio
import json
import subprocess
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from reme.plugins.context_agent.sessions.workspace_files import WorkspaceFiles

from ...runtime.tools import agent_tool_definition, tool_name
from .rollout_records import read_records

# The catalog controls tools for known models. Feature gates also cover the
# synthetic defaults Codex uses for other providers' model names.
_NATIVE_FEATURES = (
    "shell_tool",
    "view_image",
    "goals",
    "multi_agent",
    "multi_agent_v2",
    "code_mode",
    "code_mode_only",
    "js_repl",
    "current_time_reminder",
    "sleep_tool",
    "send_message_to_user_async",
    "request_permissions_tool",
    "deferred_executor",
    "token_budget",
    "apps",
    "plugins",
    "image_generation",
    "config_tools",
    "skill_search",
    "tool_search",
)


def bind_dynamic_tools(jobs, injected):
    """Derive declarations and dispatch targets from the same ordered jobs."""
    tools = []
    targets = {}
    for job in jobs:
        name = tool_name(job.name)
        if name in targets:
            raise ValueError(f"Duplicate Codex tool: {name}")
        description, parameters = agent_tool_definition(job, injected)
        tools.append({"name": name, "description": description, "inputSchema": parameters})
        targets[name] = job
    return tools, targets


def saved_dynamic_tools(path: Path, thread_id: str):
    """Read only the native session header. Codex omits dynamic_tools for an empty set."""
    with closing(read_records(path, thread_id)) as records:
        header = next(records, None)
    if not header or header.get("type") != "session_meta":
        raise ValueError("Cannot verify Codex tools without session metadata")
    return [
        {key: tool[key] for key in ("name", "description", "inputSchema")}
        for tool in header["payload"].get("dynamic_tools", [])
    ]


def _bundled_catalog(codex_bin: str | None) -> dict:
    """Read the exact SDK binary's built-in metadata without refreshing from the network."""
    from openai_codex.client import CodexConfig, _resolve_codex_bin

    binary = _resolve_codex_bin(CodexConfig(codex_bin=codex_bin))
    result = subprocess.run([str(binary), "debug", "models", "--bundled"], capture_output=True, check=True, timeout=30)
    return json.loads(result.stdout)


@lru_cache(maxsize=4)
def _catalog_data(codex_bin: str | None, source: str | None) -> str:
    catalog = json.loads(source) if source is not None else _bundled_catalog(codex_bin)
    # Preserve model names, reasoning levels, context limits and provider metadata.
    models = [
        {
            **model,
            "shell_type": "disabled",
            "apply_patch_tool_type": None,
            "tool_mode": "direct",
            "multi_agent_version": "disabled",
            "experimental_supported_tools": [],
            "supports_search_tool": False,
        }
        for model in catalog["models"]
    ]
    return json.dumps({**catalog, "models": models}, ensure_ascii=False)


def _restricted_catalog(home: Path, codex_bin: str | None, source: Path | None) -> str:
    data = _catalog_data(codex_bin, source.read_text(encoding="utf-8") if source else None)
    files = WorkspaceFiles(home)
    path = files.path(f"reme-tools-{sha256(data.encode()).hexdigest()}.json")
    if not path.exists() or files.read(path) != data:
        files.write(path, data)
    return str(path)


async def reme_only_config(codex, home: Path, codex_bin: str | None, cwd: str | None, config: dict) -> dict:
    """Keep ReMe dynamic tools and disable native tools for this thread only."""
    from openai_codex.generated.v2_all import ConfigReadResponse

    response = await codex._client.request("config/read", {"cwd": cwd}, response_model=ConfigReadResponse)
    defaults = response.config.model_dump()
    source = config.get("model_catalog_json") or defaults.get("model_catalog_json")
    source_path = Path(cwd or ".") / source if source else None
    catalog = await asyncio.to_thread(_restricted_catalog, home, codex_bin, source_path)
    # A nested server replacement loses its transport. Only override the enabled bit.
    servers = {f"mcp_servers.{name}.enabled": False for name in defaults.get("mcp_servers", {})}
    features = dict.fromkeys(_NATIVE_FEATURES, False)
    settings = {key: value for key, value in config.items() if not key.startswith(("mcp_servers.", "tools."))}
    settings.pop("mcp_servers", None)
    settings.pop("agents.enabled", None)
    for key in features:
        settings.pop(f"features.{key}", None)
    return {
        **settings,
        **servers,
        "model_catalog_json": catalog,
        # Persist the disabled multi-agent mode in session metadata before the first turn.
        # Feature flags alone let Codex fall back to v1 when resuming an empty thread.
        "agents": {**config.get("agents", {}), "enabled": False},
        "features": {**config.get("features", {}), **features},
        "web_search": "disabled",
        "tools": {"experimental_request_user_input": {"enabled": False}, "update_plan": {"enabled": False}},
    }
