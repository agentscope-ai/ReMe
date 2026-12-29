# reme-app

[简体中文](https://github.com/agentscope-ai/ReMe/blob/main/app/README_ZH.md)

Build a Python application with a CLI, HTTP, MCP and a Python API. The package provides Jobs, Steps, Components, scheduled work and background Tasks. It works without a Rust engine or a memory plugin.

```bash
pip install reme-app
```

```python
import asyncio
from reme_app import Application


class Demo(Application):
    app_name = "demo"


async def main():
    async with Demo() as app:
        print((await app.call("version")).answer)


asyncio.run(main())
```

The application name selects `DEMO_TOKEN`, `DEMO_URL`, the `.demo/` workspace and the `demo.plugins` plugin group. Set the application's own `version` and `defaults` on the subclass. Install `reme-app[agents]` for AgentScope, Claude Code and Codex.

Use short names in `backend`, `refs` and `job_tools`. If two plugins declare a Job with the same name, the application fails to start. Different component types can each have an instance named `default`.

## Run and extend an application

Importing `Application` or `BaseTask` leaves the Job executor and server packages unloaded. A standalone Task can read deployment settings without loading the built-in Job steps. Local Jobs use the application directly. The HTTP server mounts MCP, web assets and custom routes only when configured.

`Application` compiles and restores configuration. A host selects defaults with `select_preset` and `select_plugins`, applies domain rules in `configure(merged, assembly)`, and checks the result in `validate_config`. Add generated components with `assembly.add_component`. Inspect an assembled object with `app.loaded_component(kind, name)` or start it with `await app.component(kind, name)`.

Define Jobs in configuration. Annotate `ctx` as `JobContext[MyRequest]` for editor hints. The Step’s `input_model` controls runtime validation. Read the current caller through `ctx.caller`. Share values through `ctx.values` and emit progress with `await ctx.emit(data)`. Follow parallel branches with a Step that combines their results when needed.

`await app.call(name)` returns a `Response`. `app.stream(name)` yields `JobChunk` events and ends with a `done` event carrying the same `Response` in `data`. An unknown, disabled, or hidden Job emits a single failed `done` with error code `not_found`. Calling an application before startup raises `FlowError`. Nested calls retain the current identity and stay within the same application. Model streams use `AgentChunk`.

`BaseTask.execute(ctx)` runs synchronously. A Step submits a top-level task with `await ctx.tasks.submit(name, args=...)`. The daemon manages its worker process. A parent calls `ctx.run_task(name, args=...)` in that process. Each child gets its own ID and directory. The host selects inputs for the registered class in `task_inputs(cls, task, config, paths)`. Tasks read `ctx.inputs` and have no application or component access.

## Use a component without an Application

`BaseComponent` takes four keyword-only arguments, `name`, `backend`, `settings` and `refs`. Pass `settings` as a dictionary or an instance of the component’s declared `settings_model`.

In application YAML, `refs` holds instance names. In standalone Python, pass running instances and close them yourself. This example makes no model calls and verifies that the server stays open after the wrapper closes.

```python
import asyncio
from reme_app.components.agent_wrapper.codex import CodexAgentWrapper
from reme_app.components.codex_app_server.sdk import SdkCodexAppServer


async def main():
    async with SdkCodexAppServer() as server:
        async with CodexAgentWrapper(
            settings={"base_system_prompt": "Answer in one sentence."},
            refs={"app_server": server},
        ) as agent:
            assert agent.app_server is server
        assert server.is_started


asyncio.run(main())
```

Use `_init(self)` to initialize attributes from validated settings. Call `super()._init()` first if the parent initializes state. Dependencies become available in `_start(self)`, where you can open resources. Release them in `_close(self)`.

## Customize a Job tool

Set `job_tools` on the wrapper. Each turn binds one `BoundTool` per enabled Job. The default application uses the Job's description, input schema and execution logic. Override `bind_agent_tool` to customize a tool before it reaches the SDK.

```python
from dataclasses import replace

from reme_app import Application
from reme_app.core import BoundTool


class Demo(Application):
    app_name = "demo"

    def bind_agent_tool(self, tool: BoundTool) -> BoundTool:
        if tool.name == "version":
            return replace(tool, description="Show the running application version.")
        return tool
```

Use `replace(tool, handler=handle)` to customize execution. An async `handle(call, arguments)` receives the tool arguments after authorization checks, including any injected values. Consume any private arguments, then use `await call(**arguments)` to run the original Job. The framework checks the grant again before dispatch. Each turn gets fresh tools, even when resuming a session.

## Development

Use Python 3.11 or newer. Run these commands in the [`app/` directory of the repository](https://github.com/agentscope-ai/ReMe/tree/main/app).

```bash
python -m pip install build --config-settings editable_mode=strict -e ".[agents,test]"
python -P -m pytest tests -q --durations=20
python -m build
```

The build maps `src/` to the Python package `reme_app`. Always import `reme_app`. Strict editable installs let Pyright find it from other projects. Reinstall after adding or removing modules.
