"""Translate validated Claude settings and authorized tools into SDK options."""

import os
from dataclasses import fields
from typing import TYPE_CHECKING

from ....core.agent_tools import tool_content
from ....utils.images import image_content
from ....utils.network import LOOPBACK_HOST

if TYPE_CHECKING:
    from claude_agent_sdk import ClaudeAgentOptions

    from ....core.agent_tools import BoundTool


def sdk_options():
    from claude_agent_sdk import ClaudeAgentOptions

    wrapper_fields = {"cwd", "system_prompt", "skills", "output_format"}
    return {field.name for field in fields(ClaudeAgentOptions)} - wrapper_fields


def _make_tool(job: "BoundTool"):
    from claude_agent_sdk import SdkMcpTool

    async def run_job(args):
        response = await job.invoke(dict(args))
        text, previews = tool_content(response)
        blocks = [{"type": "text", "text": text}] if text is not None else []
        blocks.extend(image_content(item).model_dump(by_alias=True, exclude_none=True) for item in previews)
        return {"content": blocks, "is_error": not response.success}

    return SdkMcpTool(
        name=job.name,
        description=job.description,
        input_schema=job.schema(),
        handler=run_job,
    )


def web_search_mode(options, relay):
    if not options["native_tools"]:
        return "disabled"
    tools = options.get("tools")
    if "WebSearch" in (options.get("disallowed_tools") or ()) or isinstance(tools, list) and "WebSearch" not in tools:
        return "disabled"
    if relay is None or options.get("base_url"):
        return "direct"
    return "relay" if relay.endpoint else "unavailable"


def build_options(
    kwargs, *, cwd, environment, server_name, relay, search_mode: str, stream: bool
) -> "ClaudeAgentOptions":
    """Build SDK options for session management or a streaming reply."""
    from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server

    option_kwargs = {key: kwargs[key] for key in sdk_options() if key in kwargs}
    prompt = kwargs["system_prompt"]
    option_kwargs["system_prompt"] = {"type": "custom", "prompt": prompt, "snapshot": False}
    sdk_tools = [_make_tool(job) for job in kwargs["bound_tools"]]
    native_tools = kwargs["native_tools"]
    if not native_tools:
        option_kwargs.update(
            tools=[], skills=[], mcp_servers={}, strict_mcp_config=True, plugins=[], setting_sources=[]
        )
    isolated = kwargs["isolated"]
    if isolated:
        # The SDK appends extra CLI flags after --tools. A shared wrapper must
        # not re-enable native tools or bring its own agents into this batch.
        option_kwargs.update(
            allowed_tools=[],
            agents=None,
            extra_args={"no-session-persistence": None},
            session_store=None,
            add_dirs=[],
            hooks=None,
            settings=None,
            verbatim_prompts=True,
        )
    if kwargs.get("sandbox") == "workspace-write":
        network_access = kwargs.get("sandbox_network_access")
        network = {"strictAllowlist": True, "allowedDomains": ["*"] if network_access else []}
        if network_access is False:
            network["deniedDomains"] = ["*"]
        option_kwargs["sandbox"] = {
            "enabled": True,
            "allowUnsandboxedCommands": False,
            "failIfUnavailable": True,
            "network": network,
        }
    elif kwargs.get("sandbox") == "full-access":
        option_kwargs["sandbox"] = {"enabled": False}
    elif kwargs.get("sandbox") == "read-only":
        # Claude separates its command sandbox from the available file tools.
        option_kwargs.pop("sandbox", None)
        requested = option_kwargs.get("tools")
        readers = ["Read", "Glob", "Grep", "WebSearch", "WebFetch"]
        option_kwargs["tools"] = (
            [name for name in requested if name in readers] if isinstance(requested, list) else readers
        )
    if stream:
        option_kwargs["include_partial_messages"] = True
    opts = ClaudeAgentOptions(cwd=cwd, **option_kwargs)

    opts.env = dict(opts.env)
    opts.env.update(environment)
    if isolated:
        # Bare mode skips CLAUDE.md, auto memory and the CLI's environment prompt.
        opts.env["CLAUDE_CODE_SIMPLE"] = "1"
    if not native_tools:
        # Tool search can inject DeferredToolPlaceholder even with an explicit empty tool list.
        opts.env["ENABLE_TOOL_SEARCH"] = "false"
    api_key = kwargs.get("api_key")
    base_url = kwargs.get("base_url")
    if not base_url and relay is not None:
        base_url = relay.endpoint or relay.upstream
        environment = {**os.environ, **opts.env}
        bypass = environment.get("no_proxy") or environment.get("NO_PROXY", "")
        opts.env["no_proxy"] = opts.env["NO_PROXY"] = f"{bypass},{LOOPBACK_HOST}".lstrip(",")
    if search_mode in ("disabled", "unavailable"):
        opts.disallowed_tools = list(dict.fromkeys([*(opts.disallowed_tools or []), "WebSearch"]))
    extra_env_dict = {
        "ANTHROPIC_AUTH_TOKEN": api_key if isinstance(api_key, str) else "",
        "ANTHROPIC_BASE_URL": base_url if isinstance(base_url, str) else "",
    }
    if opts.model:
        extra_env_dict.update(
            {
                "ANTHROPIC_MODEL": opts.model,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": opts.model,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": opts.model,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": opts.model,
            },
        )
    opts.env.update(extra_env_dict)
    if sdk_tools:
        if not isinstance(opts.mcp_servers, dict):
            raise ValueError(
                "job_tools require mcp_servers to be a mapping so the application SDK server can be merged"
            )
        opts.mcp_servers = dict(opts.mcp_servers)
        if server_name in opts.mcp_servers:
            raise ValueError(f"mcp_servers already contains reserved server name {server_name!r}")
        opts.mcp_servers[server_name] = create_sdk_mcp_server(
            name=server_name,
            tools=sdk_tools,
        )
        opts.allowed_tools = list(opts.allowed_tools)
        opts.allowed_tools.extend(f"mcp__{server_name}__{tool.name}" for tool in sdk_tools)

    if (output_schema := kwargs.get("output_schema")) is not None:
        opts.output_format = {"type": "json_schema", "schema": output_schema}

    return opts
