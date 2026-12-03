"""ReMe's configuration surface for Hermes' generic memory settings UI."""

# pylint: disable=no-name-in-module

from plugins.memory.config_schema import (
    KIND_NUMBER,
    KIND_TEXT,
    ProviderConfigSchema,
    ProviderField,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="reme",
    label="ReMe",
    docs_url="https://github.com/agentscope-ai/ReMe/tree/main/integrations/hermes_agent",
    fields=(
        ProviderField(
            key="endpoint",
            label="HTTP endpoint",
            kind=KIND_TEXT,
            default="http://127.0.0.1:2333",
            description="URL of the ReMe HTTP service.",
            placeholder="http://127.0.0.1:2333",
            inline=True,
        ),
        ProviderField(
            key="recall_limit",
            label="Recall limit",
            kind=KIND_NUMBER,
            default="5",
            description="Maximum number of search results included before a model call.",
            group="Recall",
        ),
        ProviderField(
            key="recall_timeout",
            label="Recall timeout (seconds)",
            kind=KIND_NUMBER,
            default="5",
            group="Timeouts",
        ),
        ProviderField(
            key="request_timeout",
            label="Write timeout (seconds)",
            kind=KIND_NUMBER,
            default="600",
            group="Timeouts",
        ),
        ProviderField(
            key="health_timeout",
            label="Health timeout (seconds)",
            kind=KIND_NUMBER,
            default="2",
            group="Timeouts",
        ),
        ProviderField(
            key="health_retry_seconds",
            label="Health retry delay (seconds)",
            kind=KIND_NUMBER,
            default="30",
            group="Timeouts",
        ),
        ProviderField(
            key="shutdown_timeout",
            label="Shutdown timeout (seconds)",
            kind=KIND_NUMBER,
            default="30",
            group="Timeouts",
        ),
    ),
)
