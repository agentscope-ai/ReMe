# ReMe Framework

## 1. Overview

**Application assembles components and Jobs. Each Job runs its configured Steps, which use components.** HTTP and MCP publish Jobs to clients. The CLI can also run the same Jobs locally.

<p align="center">
  <img src="../figure/framework-structure.svg" alt="ReMe framework structure: CLI, Service, Application, Job, Step, and Component" width="92%">
</p>

To run and use ReMe first, see [Quick Start](./quick_start.md). For workspace file semantics, see
[Memory as File](./memory_as_file.md). User-facing guides for retrieval, automatic memory, and proactive reading are
[Memory Search](./memory_search.md), [Auto Memory](./auto_memory.md), [Auto Resource](./auto_resource.md),
[Auto Dream](./auto_dream.md), and [Proactive](./proactive.md).

### Capability Boundary

ReMe v4 focuses on long-term memory: it distills conversations and resources into `daily/`, organizes them into
`digest/`, and exposes write, retrieval, and proactive-read capabilities through the CLI, HTTP, and MCP.

Single-session context-window management is outside the scope of ReMe v4. This includes compressing the current
conversation, injecting summaries, trimming tool output, or providing an independent `/compact` interface. Those
capabilities belong in the host agent framework. ReMe accepts conversations, resources, and file changes that have
already occurred and persists the information with long-term value.

```mermaid
flowchart LR
    CLI["reme CLI<br/>reme/reme.py"] --> Client["Client<br/>http / mcp"]
    Client --> Service["Service<br/>HTTP / MCP"]
    Service --> App["Application<br/>reme/core/application.py"]
    CLI -->|"start job=..."| App
    App --> Jobs["Jobs<br/>base / stream / background / cron"]
    Jobs --> Steps["Steps<br/>reme/steps/**"]
    Steps --> Ctx["RuntimeContext<br/>data + Response + stream queue"]
    Steps --> Components["Components<br/>file_system / index / search / agent"]
    Components --> Workspace["Workspace<br/>daily / digest / resource"]
```

Core layers:

| Layer       | Main location              | Responsibility                                                                                    |
|-------------|----------------------------|---------------------------------------------------------------------------------------------------|
| CLI | `reme/reme.py`, `reme/services/cli/` | Dispatch startup, one-shot execution, remote calls and local plugin management. |
| Service     | `reme/services/` | Register Jobs as HTTP endpoints or MCP tools.                                                     |
| Application | `reme/core/application.py`      | Assemble configured objects, start them in dependency order, close them, and invoke Jobs.         |
| Job         | `reme/jobs/`     | Orchestrate Steps and select normal, streaming, background, or scheduled execution.               |
| Step        | `reme/steps/`              | Atomic business operations such as file I/O, retrieval, indexing, and self-evolution.             |
| Component   | `reme/components/`         | Reusable infrastructure such as file_system, file_graph, keyword_index, and agent_wrapper.         |
| Schema      | `reme/schema/`             | Data structures such as `Request`, `Response`, `RemePath`, `FileNode`, and configuration models. |
| Config      | `reme/config/`             | Configuration loading and CLI overrides. |
| Built-in resources | `reme/builtin/` | Application configurations and agent skills.                                     |

## 2. Directory Structure

```text
reme/
  __init__.py
  _version.py
  constants.py
  reme.py
  builtin/
    config/     file_system.yaml, default.yaml, studio.yaml, connector.yaml, _managed.yaml
    skills/     reme/, record-skill/, index-skill/, reminder_skill/ and their _zh variants
  components/   agent, client, file_system, index, location, search, speech, storage
  config/       arguments.py, environment.py, loader.py, start.py
  core/         application.py, component.py, context.py, dependencies.py, graph.py, history.py, job_scope.py, registry.py
  daemon/
  enumeration/
  jobs/         base.py, sequential.py, stream.py, background.py, cron.py
  plugin/       installed.py, manager.py, manifest.py, validation.py
  schema/
  services/     base.py, access.py, banner.py, cli/, http/, mcp/
  steps/        base_step.py, agent/, file_system/, index/, location/, search/, speech.py, system/
  utils/
```

`reme.py` dispatches commands. `config/` handles arguments, environment variables and configuration. `default.yaml` and `connector.yaml` each extend `file_system.yaml`. `studio.yaml` extends `default.yaml`. Services expose Jobs, Jobs compose Steps, and Steps use components. Process discovery and managed restarts live in `daemon/`.

The application locks the workspace on startup. The default FileSystem prepares workspace directories through its selected storage backend. Indexes can be rebuilt from source files.

## 3. Startup and Call Chain

### 3.1 CLI

The entry point is `reme/reme.py::main()`:

```mermaid
flowchart LR
    A["main()"] --> B{action}
    B -->|plugins| C["plugin_cli()"]
    B -->|start| D["start_application()"]
    D -->|"job=..."| E["run_local()"]
    D -->|http| F["run_supervised() → managed_server()"]
    D -->|"MCP / plugin"| G["create_service(app).serve(app)"]
    B -->|find_reme| H["cli_find_reme()"]
    B -->|mcp| I["serve_stdio()"]
    B -->|remote| J["call_server() → Client"]
```

Start a service in one terminal and leave it running; omit `config` to use the default configuration:

```bash
reme start
```

From another terminal, call Jobs through the running service:

```bash
reme version
reme search query="memory" limit=5
reme search query="memory" backend=mcp
```

Configuration parsing supports:

| Capability             | Source                  | Description                                                              |
|------------------------|-------------------------|--------------------------------------------------------------------------|
| Default configuration  | `resolve_app_config()`  | Load `reme/builtin/config/default.yaml` when `config` is not specified.          |
| Explicit configuration | `config=<name-or-path>` | Accept a built-in configuration name or a YAML/JSON file path.           |
| Dot notation           | `parse_dot_notation()`  | For example, `service.port=8181`.                                        |
| Environment variables  | `_expand_env_vars()`    | Support `${VAR}` and `${VAR:-default}`.                                  |
| Value conversion       | `_convert_value()`      | Convert bool, int, float, JSON list/dict, and null values automatically. |

### 3.2 Service

`create_service(app)` selects a backend from the application registry. HTTP and MCP register Jobs before listening. The service enters and exits the application context during startup and shutdown.

Set the optional `service.jobs` list to restrict HTTP or MCP exposure to those job names. If omitted, all jobs with
`enable_serve: true` remain eligible; an empty list exposes none. The whitelist does not override `enable_serve: false`.
When the list is configured, a missing, disabled, unsupported, or invalid selected job fails service startup.

```mermaid
flowchart LR
    A["create_service(app)"] --> B["build_service(app)"]
    B --> C["add_jobs(app)"]
    C --> D["visible_jobs(app.context)"]
    D --> E["add_job(job)"]
    E --> F["HTTP / MCP"]
    F --> G["lifespan → async with app"]
```

Set `enable_tool: false` to keep a served Job available over HTTP while excluding it from MCP and embedded agents. The transport rules below assume `enable_tool: true`.

| Job type | HTTP | MCP |
| --- | --- | --- |
| JSON request | `POST /<job.name>` returns a `Response` | Register as a tool |
| Stream | SSE chunks and a termination marker | Skip |
| `upload` and `download` | Dedicated routes stream bytes | [Local stdio tools](./services.md#file-transfers) take a disk path and a ReMe URI |
| Cron with `enable_serve: true` | One phase per POST | One tool with a `phase` argument |
| Background, disabled or private | No generic endpoint | Skip |

Set `service.web_enabled=true` to mount Studio. Select a directory through `service.web_static_dir` or `REME_WEB_STATIC_DIR`, or use the `web` extra to install Studio. Job APIs remain available if the static assets are missing.

MCP can inject server-owned arguments through `injected_job_kwargs`. Callers cannot override these arguments. Set `tool_error_on_failure: true` to expose an unsuccessful `Response` as a tool error.

## 4. Registry and Dependency Injection

### 4.1 Global Registry R

ReMe uses the process-wide singleton `R = ComponentRegistry()`. Every component, Job, and Step is registered with
`@R.register("name")`.

```python
from ...core.registry import R


@R.register("version_step")
class VersionStep(BaseStep):
    ...
```

The registry key is:

```text
(component_type, register_name) -> class
```

`component_type` comes from a class attribute:

| Type      | Class attribute                                           |
|-----------|-----------------------------------------------------------|
| Step      | `BaseStep.component_type = ComponentEnum.STEP`            |
| Job       | `BaseJob.component_type = ComponentEnum.JOB`              |
| Service   | `BaseService.component_type = ComponentEnum.SERVICE`      |
| FileSystem | `BaseFileSystem.component_type = ComponentEnum.FILE_SYSTEM` |

The same backend name can therefore exist under different component types. For example, `http` can be both a service
backend and a client backend.

`ComponentEnum` provides the built-in identifiers, but installed plugins may declare a new type with a namespaced
string such as `example.reranker`. Custom identifiers use lowercase letters and numbers separated by `.`, `_`, or `-`.
They are configured under `components` and participate in the same dependency ordering and lifecycle as built-ins.

### 4.2 Built-in and Plugin Registration

`reme/__init__.py` imports `components → jobs → steps → services` in order and calls `R.freeze()`. Each `Application` receives a mutable copy. Runtime code resolves backends through the application's
registry rather than changing the process-wide template. ReMe then loads only the installed plugins explicitly named by
`plugins` in the resolved configuration. A plugin exposes its package through the `reme.plugins` Python entry-point
group. The package's `plugin.yaml` has two optional mappings: `backends` maps registration names to
`module:Class` targets, and `application_defaults` contributes a low-priority `ApplicationConfig` fragment. The
entry-point name is the plugin's identity.
Plugins are enabled explicitly through the application config's `plugins` list or a `plugins=[...]` CLI override.
Plugin registration therefore stays local to one application;
duplicate `(component_type, backend)` providers fail during assembly instead of overwriting each other.

Use `extends` to inherit a built-in, installed named, or file-based configuration. Run `reme plugins list` to inspect installed plugins and `reme plugins validate <name>` to check whether a plugin loads. Install and validate historical benchmark plugins in an environment with their declared ReMe version.

### 4.3 Component.bind

Dependencies between components are declared with `BaseComponent.bind()`. At startup,
`Application._topological_order()` reads every component's `dependencies` and starts them in topological order.

```mermaid
flowchart LR
    A["Component.__init__<br/>self.keyword_index = self.bind(...)"] --> B["Dependency placeholder"]
    B --> C["Application._topological_order()"]
    C --> D["component.start()"]
    D --> E["_resolve_bindings()"]
    E --> F["self.keyword_index = app_context.components[type][name]"]
    F --> G["component._start()"]
```

Rules for `BaseComponent.bind(name, BaseClass, optional=True)`:

| Scenario                                | Behavior                                                   |
|-----------------------------------------|------------------------------------------------------------|
| `name` is empty                         | Return `None` and skip the dependency.                     |
| `app_context` exists                    | Look up `app_context.components[ctype][name]`.             |
| Dependency missing and `optional=True`  | Resolve to `None`.                                         |
| Dependency missing and `optional=False` | Fail at startup.                                           |
| Standalone mode                         | A private component can be created with `default_factory`. |

### 4.4 Ref

A Step declares each dependency with `Ref` from `reme.core.dependencies`. Resolution looks for an instance in Step arguments and then the runtime context. Otherwise it selects a named application component, using `default` when no name is specified. The cache lasts for one invocation.

For example, `WebSearchStep` declares `search = Ref(BaseSearch, ComponentEnum.SEARCH)`. Setting `search: default` on the Step selects `components.search.default`.

## 5. Application Lifecycle

The Application converts configuration into runtime objects and starts and closes them in order.

```mermaid
flowchart LR
    A["Application(**kwargs)"] --> B["ApplicationContext(**kwargs)<br/>parse ApplicationConfig"]
    B --> C["_init_components()"]
    C --> D["_init_jobs()"]
    D --> E["async with app"]
    E --> F["app.run_job() / app.run_stream_job()"]
    F --> G["app.close()"]
```

Startup order in `Application._start()`:

```mermaid
flowchart LR
    A["create optional thread_pool"] --> B["topologically sort components"]
    B --> C["start components"]
    C --> D["start SequentialJob"]
    D --> E["start StreamJob"]
    E --> F["start BackgroundJob"]
    F --> G["start CronJob"]
```

During shutdown, objects in `_started_components` are closed in reverse order so dependents close before their
dependencies.

## 6. Job Model

A Job is the orchestration unit for an externally callable capability or background task. Jobs are configured under
`jobs:`
in `reme/builtin/config/default.yaml`.

### 6.1 SequentialJob

`BaseJob` is the abstract class for Step resolution and execution tracking. The `base` backend selects `SequentialJob`, which runs Steps in order.

```mermaid
flowchart LR
    Caller["Caller"] --> Job["SequentialJob<br/>job(**kwargs)"]
    Job --> Ctx["RuntimeContext<br/>merged_kwargs"]
    Ctx --> S1["Step 1<br/>await step(context)"]
    S1 --> D1["read/write context.data / response"]
    D1 --> S2["Step 2<br/>await step(context)"]
    S2 --> D2["read/write context.data / response"]
    D2 --> Resp["context.response"]
    Resp --> Caller
```

Important source behavior:

| Source             | Behavior                                                                         |
|--------------------|----------------------------------------------------------------------------------|
| `_start()`         | Parse each Step config from YAML into `(step_cls, params)`.                      |
| `_build_steps()`   | Create new Step instances for every call, avoiding state shared across requests. |
| `__call__()`       | Create a `RuntimeContext` and execute Steps sequentially.                        |
| Exception handling | Catch the exception, set `response.success=False`, and set `answer=str(e)`.      |

### 6.2 StreamJob

The application, one-shot CLI and HTTP share `StreamJob.stream()`. It creates the queue using `stream_queue_size` and cancels and joins the producer on early exit. HTTP handles SSE and heartbeats.

| Behavior    | Description                                                |
|-------------|------------------------------------------------------------|
| Context     | Includes `stream_queue`.                                   |
| Step output | Call `context.add_stream_string(text, ChunkEnum.CONTENT)`. |
| Exception   | Write `ChunkEnum.ERROR`.                                   |
| Completion  | Always send a `DONE` chunk.                                |

### 6.3 BackgroundJob

`BackgroundJob` runs long-lived loops such as file watchers. Its constructor forces `enable_serve=False`.

```mermaid
flowchart LR
    A["Application starts BackgroundJob"] --> B["_start() creates stop_event and task"]
    B --> C["_run_with_supervisor()"]
    C --> D["await self()"]
    D --> E{"exception?"}
    E -->|no, returned normally| F["finish"]
    E -->|yes and supervisor = True| G["exponential backoff + jitter"]
    G --> C
    E -->|yes and supervisor = False| H["raise exception"]
    I["close()"] --> J["stop_event.set()"]
    J --> K["wait close_timeout; cancel on timeout"]
```

By default, a background Job runs its configured `steps` in order and exits. For a custom loop, override
`async def _run(self, context)`, check `context.stop_event.is_set()` regularly, and return `context.response`
on normal exit. Let exceptions reach the supervisor so it can retry. Each retry receives a fresh context and,
when tracking is enabled, a separate execution record.

### 6.4 CronJob

`CronJob` and `BackgroundJob` share task supervision. A Cron Job also has a schedule.

```yaml
jobs:
  nightly_version:
    backend: cron
    cron: "0 3 * * *"
    steps:
      - backend: version_step
```

Cron uses `croniter` and `app_config.timezone` to calculate triggers. [Startup and manual phases](./configuration.md#cron-initialization) use independent Step lists. The supervisor retries startup failures. Scheduled failures leave the next trigger in place.

### 6.5 Default Job Types

In `default`, `version` and `search` use `base` to return one response each. In `studio`, `chat` uses `stream` to send events. Background Jobs stay internal. Cron Jobs are private by default.

## 7. Step Model

A Step extends `BaseStep` and implements `execute()`. For example, `fs_shell_step` and `fs_python_step` validate input and narrow the request’s file access before asking FileSystem to execute the command or script.

```mermaid
flowchart LR
    A["Job._build_steps()"] --> B["Step.__init__()"]
    B --> C["load prompt<br/>class-named YAML + prompt_dict override"]
    C --> D["Step.__call__(context, **kwargs)"]
    D --> E["clear Ref cache"]
    E --> F["RuntimeContext.from_context()"]
    F --> G["input_mapping"]
    G --> H["execute()"]
    H --> I["output_mapping"]
    I --> J["return result"]
```

### 7.1 RuntimeContext

`RuntimeContext` is shared by all Steps within one Job invocation:

| Field          | Description                                                                |
|----------------|----------------------------------------------------------------------------|
| `response`     | Final `Response(answer, success, metadata)`.                               |
| `data`         | Free-form dictionary containing input parameters and intermediate results. |
| `stream_queue` | Output queue for streaming Jobs.                                           |
| `stop_event`   | Stop signal for background Jobs.                                           |

Common Step code:

```python
assert self.context is not None
query = self.context.get("query", "")
self.context["processed_query"] = query.strip().lower()
self.context.response.answer = "..."
self.context.response.metadata["key"] = "value"
return self.context.response
```

### 7.2 input_mapping / output_mapping

`BaseStep.__call__()` invokes `RuntimeContext.apply_mapping()` before and after execution:

```yaml
steps:
  - backend: some_step
    input_mapping:
      user_query: query
    output_mapping:
      result: final_result
```

The semantics are to copy `context.data[source]` to `context.data[target]`.

### 7.3 dispatch_steps

Within a Step’s `execute()`, `await self.dispatch_steps(["version_step"])` creates a child Step by registered name. A configuration dictionary with a `backend` key also works. Child Steps share the current context and response.

## 8. Components in the Built-in Configurations

`default` provides storage, the file system and three indexes. `studio` inherits these components and adds location, model, agent, web search and speech components.

| Component | Instance | Backend |
| --- | --- | --- |
| `storage` | `local` | `local` |
| `file_system` | `default` | `base` |
| `keyword_index` | `default` | `bm25` |
| `tag_index`, `file_graph`, `location` | `default` | `local` |
| `as_llm` | `default` | `${LLM_BACKEND:-openai}` |
| `agent_wrapper` | `default` | `agentscope` |
| `search`, `asr`, `tts` | `default` | `dashscope` |

All three agent backends execute through `reply_stream()`. `reply()` collects that same stream into an
[`AgentReply`](../../reme/schema/agent_reply.py) dictionary: `session_id`, final text in `result`,
`structured_output`, invocation-scoped `usage`, `status`, `error`, `raw`, and the complete ordered JSON `events`.
Both modes accept `output_schema`. Only `completed` is successful; `failed`, `interrupted`, and `waiting` preserve
incomplete outcomes. Setup/transport errors and caller cancellation propagate. Both modes record reported token
usage once per invocation; unavailable usage remains null.

[`StreamChunk`](../../reme/schema/stream_chunk.py) uses `start`, append-only `delta`, and `end` operations.
Non-null start/end payloads replace a block's accumulated content; null leaves it unchanged, and an empty string
clears it. Session, turn, message, block, and tool-call IDs correlate updates. `metadata.native` retains complete
provider events, including unknown fields and diagnostic notifications. `reply_end.chunk` carries the outcome
fields above, excluding `events`; `reply_start`/`reply_end` delimit one invocation, while DONE only closes transport.
`collect_reply(stream)` and `replay_reply(reply)` convert between the async stream and JSON result without losing
payloads, order, native metadata, or terminal state. Collection fails if the terminal outcome is missing or repeated.

`raw` preserves native results: AgentScope's final message in `raw.message` plus an optional
`raw.structured_response`, Claude's `ResultMessage`, or Codex's `TurnResult`. Persist the full AgentReply for exact
replay; native session history supplies item snapshots rather than the original stream's deltas.
Studio reconciles block snapshots, displays structured output and terminal states, and retains live events through
history refreshes. Raw HTTP `stream_chunks()` includes errors and DONE; CLI/text helpers handle errors separately.
Text-only producers use the default `delta` operation.

AgentScope wrappers implement the session operations without changing the agent's generation flow. `resume` restores
model context; an explicit `session_id` starts fresh context under that ID while retaining its display history.
Each `{mem_session_dir}/agentscope/<UUID>.jsonl` atomically stores the current SDK state and a committed byte offset into
`agentscope/history/<UUID>.jsonl`. The paired append-only display log records only new or changed message tails;
completed block snapshots replace their live deltas. Serialization and parsing run off the event loop. Back up both
files together. Readers ignore uncommitted history tails, and the next writer removes only that uncommitted suffix.
Compaction preserves displayed messages. Replies, compaction and idle appends share a session lock; reads and forks do
not wait behind generation. Immediate appends queue until a safe model-input or reply boundary and return after
persistence. Appends retain their delivery policy and are idempotent by `message_id` across restarts.
Pending approval or external execution is reported as active. Ownership and live status
are scoped to the Application; independent processes must not write the same session concurrently.

Codex wrappers reference `app_server: default` or `app_server: oauth`. Multiple wrappers can share one server while
keeping their own models, instructions and conversations. Omit `session_id` to start a new thread; pass a returned
`session_id` to continue it. Different threads can execute concurrently; operations on one thread are serialized.

Pass `fork_session=True` with `resume` or `session_id` to inherit native conversation context.
Models, instructions, turn settings and job tools come from the current wrapper configuration and call arguments.
After restart, the application configuration and Steps reconstruct these settings.
An empty source without a native rollout starts an independent
thread with the current configuration. Rejected or cancelled preparation retains the previous live settings and tools.

`create_session()` retains in-process turn settings such as `effort` before the first query.
`output_schema` applies only to the current invocation; omission uses the calling wrapper's default, and explicit
`None` disables that default for this invocation.

A disposable read-only fork receives the selected Chat inbox entries in its prompt. It reads relevant source records and submits its decision through `submit_chat_reply`.
Only explicitly submitted text is appended to the foreground conversation; fork reasoning and ordinary replies stay
outside it. Codex stores injected content in its native rollout without a second application-authored message copy.
`reme_agents/` contains task configuration, event inboxes, personal memory and session references.
Daily records own reminder content. Remy's Inbox stores notification references and processing receipts;
Outboxes retain delivery facts. Native conversation histories retain the conversation content.

Each Runtime owns its execution state, activity and live output. The conversation facade projects these into views for Remy and the named Runtimes. Desktop clients observe `watch_agent_session`; native Codex status notifications remain internal to operation completion and disconnect handling.
All three wrappers support `append_session(..., role="user" | "assistant")` without generating a reply; the default role
is `assistant`. Retries with the same `message_id` must retain both content and role. Injected messages keep
`source="proactive"` independently of their role, including after reload or fork.
`SessionSnapshot.revision` is an opaque content fingerprint, stable across reloads and independent of activity status.
Pass it as `expected_revision` to reject an append if the content changed, including a user injection without a new
model turn. `expected_turn_id` checks only the model-turn anchor. Both guards are checked inside the session writer
lease; an already committed matching `message_id` remains retryable with an old guard. Reminder forks carry the
source revision when submitting text, so stale decisions leave inbox items pending for reassessment.
`append_session(..., delivery="idle" | "immediate")` records the delivery mode and source session in the message.
`idle` waits for generation to finish. `immediate` can submit during a native turn. Recoverable SDK errors from session
reading and status in Codex are exposed as `ConnectionError`; validation errors and cancellation propagate.

Claude Code uses native streaming input and a zero-inference flush receipt to persist appended messages.
`{mem_session_dir}/claude_sessions/<UUID>.json` retains native locations, provenance and retry IDs across restarts;
an explicitly configured external `mem_session_dir` remains supported. History and status reads do not wait behind
generation; append and compaction share its session lease. Empty sessions contain a hidden native seed input.
`continue_conversation=True` resolves the latest main session in the current project before taking its lease,
including when using an external `session_store`; with no stored conversation it starts a new session.
Resume and fork restore the saved native `cwd`; an explicit conflicting directory is rejected. Rejected query setup
retains the previous turn anchor and approval state until native history confirms input acceptance.

The `session_read` and `session_status` jobs use the wrapper selected by their Step configuration.
Start the service with `reme start config=studio`, then use another terminal:

```bash
reme session_read session_id=YOUR_SESSION_ID
reme session_status session_id=YOUR_SESSION_ID
```

`await wrapper.get_session_path(session_id)` returns the native session file as a `Path`, or `None` when Codex
reports no path. The file may not exist before the first turn. Lookup errors propagate, and returned paths must stay
inside the configured `codex_home`. AgentScope and Claude Code also expose their native session files; Claude returns
`None` when an external `session_store` is configured. Path lookup does not resume or generate a turn.

`await wrapper.session_exists(session_id)` checks resumability, including a live empty Codex thread whose rollout
has not been created yet. Unsupported backends raise `NotImplementedError`.

The default is `approval_mode: deny_all` with `sandbox: full-access`: the SDK maps this mode to
`approval_policy: never`, so available tools run without human or model approval. Requests that need additional
permissions are rejected rather than prompting. Set `approval_mode: auto_review` to opt into the configured
automatic reviewer. Tool allowlists and injected argument constraints continue to apply.

With an API key and a custom `base_url`, the shared server configures a dedicated Responses provider that uses
HTTP/SSE by default. Set `supports_websockets: true` on `codex_app_server` only for endpoints supporting the Responses
WebSocket transport. Explicit `config_overrides` retain precedence over generated provider defaults.

API-key defaults use `qwen3.8-max` for main conversations, code reviews, subagents and native memory consolidation,
and `qwen3.8-flash` for automatic approval review and native memory extraction. The model catalog, main requests and
default subagents select `xhigh` reasoning. The catalog exposes only `xhigh`, so native approval reviews also use
that level rather than the SDK's internal `low` default. Main-model overrides use `model`
on the wrapper; the remaining native settings are explicit in `codex_app_server.default.config_overrides` and
`model_catalog`. ReMe writes this native Codex catalog as rebuildable metadata in the server's private home.
`auto_review_model_override` selects the approval model separately from the main model; changing only `model` does
not change that reviewer. Native conversation compaction uses the thread's model. OAuth uses account-supported
See [studio.yaml](../../reme/builtin/config/studio.yaml) for the default model environment variables.
the complete API-key setup using `LLM_API_KEY` and `LLM_BASE_URL`.

Configure `auth_mode`, `api_key`, `base_url`, `codex_home`, `codex_bin`, `config_overrides` and `experimental_api`
under `components.codex_app_server.<name>` (`backend: sdk`). The default Codex home is `{workspace_dir}/.codex`.
Configure separate `codex_home` values when servers need independent account or session storage.

Codex binds Jobs through `dynamicTools`. AgentScope uses function tools, and Claude Code uses an SDK MCP server.
All three check current grants by raw Job name on each call, including resumes and forks. A disconnect does not
automatically replay a tool. [File transfers](./services.md#file-transfers) open disk paths on the agent machine.

## 9. Adding a Step

### 9.1 Minimal Step

Suppose you want to add a Step that converts input text to uppercase.

Create a file such as `reme/steps/system/uppercase.py`:

```python
from ..base_step import BaseStep
from ...core.registry import R


@R.register("uppercase_step")
class UppercaseStep(BaseStep):
    async def execute(self):
        assert self.context is not None
        text = self.context.get("text", "")
        result = str(text).upper()

        self.context["uppercase_text"] = result
        self.context.response.answer = result
        self.context.response.metadata["length"] = len(result)
        return self.context.response
```

### 9.2 Registering the Step

Make sure `reme/steps/system/__init__.py` imports the new module. Add:

```python
from . import uppercase
```

The reason is that `@R.register("uppercase_step")` only executes after the module is imported.

### 9.3 Accessing Components

See [WebSearchStep](../../reme/steps/search/web_search.py). This example returns only the result text.

```python
from ...components.search import BaseSearch
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


@R.register("search_text_step")
class SearchTextStep(BaseStep):
    search = Ref(BaseSearch, ComponentEnum.SEARCH)

    async def execute(self):
        result = await self.search.search(self.context["query"])
        self.context.response.answer = result.content
        return self.context.response
```

Job validation and Steps use `RuntimeContext.arguments` for request fields. The injected `tool_context_id` and internal fields prefixed with an underscore remain in `self.context.data`.

### 9.4 Step Design Guidance

| Guidance                                                                        | Reason                                                                        |
|---------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| Read input from `context` and write intermediate results to `context`.          | A multi-Step Job passes data through the same context.                        |
| Write the final result to `context.response`.                                   | Services and clients consume the standard `Response`.                         |
| Do not store request-scoped state on a Step instance.                           | A Step is rebuilt for every Job call, and stateless Steps are easier to test. |
| A background loop that supports interruption should check `context.stop_event`. | `BackgroundJob.close()` relies on the stop event for graceful shutdown.       |
| Call `add_stream_string()` only from a StreamJob.                               | A normal Job has no stream queue.                                             |

### 9.5 Unit Test Example

A Step can be instantiated directly and passed a `RuntimeContext`:

```python
import pytest

from reme.core.context import RuntimeContext
from reme.steps.system.uppercase import UppercaseStep


@pytest.mark.asyncio
async def test_uppercase_step():
    ctx = RuntimeContext(text="hello")
    resp = await UppercaseStep()(ctx)
    assert resp.answer == "HELLO"
    assert ctx["uppercase_text"] == "HELLO"
```

## 10. Adding a Job

A Job usually requires no new Python class; configure existing Steps instead. Add a new Job backend only when a new
execution model is required.

### 10.1 Adding a Normal Request Job

Save a configuration such as `/path/to/uppercase.yaml`, inheriting the default service and adding the Job:

```yaml
extends: default

jobs:
  uppercase:
    backend: base
    description: "Convert text to uppercase."
    parameters:
      type: object
      properties:
        text:
          type: string
          description: "input text"
      required:
        - text
    steps:
      - backend: uppercase_step
```

Start that configuration in one terminal and leave it running:

```bash
reme start config=/path/to/uppercase.yaml
```

From another terminal, call the Job:

```bash
reme uppercase text="hello"
```

Call chain:

```mermaid
flowchart LR
    CLI["CLI<br/>reme uppercase text=hello"] --> HTTP["HTTP Client"]
    HTTP --> Req["POST /uppercase"]
    Req --> S["HttpService"]
    S --> J["uppercase SequentialJob<br/>job(text='hello')"]
    J --> Step["uppercase_step<br/>await step(context)"]
    Step --> Resp["context.response.answer = HELLO"]
    Resp --> JSON["Response JSON"]
    JSON --> CLIOut["CLI prints answer"]
```

### 10.2 Adding a Multi-Step Job

A Job can chain multiple Steps:

```yaml
jobs:
  demo_echo:
    backend: base
    description: "Normalize query, then echo it."
    parameters:
      type: object
      properties:
        query:
          type: string
          default: ""
        min_score:
          type: number
          default: 0.5
    steps:
      - backend: demo_echo_step1
      - backend: demo_echo_step2
```

The first Step writes:

```text
context["processed_query"]
context["adjusted_min_score"]
```

The second Step reads those fields and writes the final `response`.

### 10.3 Adding a Stream Job

Use `backend: stream` in configuration:

```yaml
jobs:
  stream_uppercase:
    backend: stream
    description: "Stream uppercase text."
    parameters:
      type: object
      properties:
        text:
          type: string
      required:
        - text
    steps:
      - backend: uppercase_prepare_step
      - backend: uppercase_stream_step
```

Example streaming Step:

```python
from ..base_step import BaseStep
from ...core.registry import R
from ...enumeration import ChunkEnum


@R.register("uppercase_stream_step")
class UppercaseStreamStep(BaseStep):
    async def execute(self):
        assert self.context is not None
        for ch in self.context.get("uppercase_text", ""):
            await self.context.add_stream_string(ch, ChunkEnum.CONTENT)
        return self.context.response
```

### 10.4 Adding a Background Job

This example assumes a registered `my_watch_step` that consumes events and handles the stop signal.

Use `backend: background` in configuration:

```yaml
jobs:
  my_watch_loop:
    backend: background
    steps:
      - backend: my_watch_step
```

Characteristics of a background Job:

| Characteristic                  | Description                                                        |
|---------------------------------|--------------------------------------------------------------------|
| Not externally exposed          | `BackgroundJob.__init__()` forces `enable_serve=False`.            |
| Has a supervisor                | Restarts with exponential backoff after an exception by default.   |
| Has a stop event                | Notifies the loop to exit during close.                            |
| Suitable for watching/consuming | File watching, queue consumption, and periodic long-running loops. |

### 10.5 Adding a Cron Job

Use `backend: cron` in configuration:

```yaml
jobs:
  daily_version:
    backend: cron
    cron: "30 3 * * *"
    steps:
      - backend: version_step
```

An invalid `cron` expression fails at startup.

### 10.6 When a New Job Backend Is Needed

Most use cases require only a new Step plus a YAML Job. Consider adding `reme/jobs/*.py` only in these cases:

| Requirement                                                         | New Job class?                 |
|---------------------------------------------------------------------|--------------------------------|
| Add a business command                                              | No; use `backend: base`.       |
| Chain existing steps                                                | No; use `steps:`.              |
| Need SSE/streaming output                                           | No; use `backend: stream`.     |
| Need a background loop                                              | No; use `backend: background`. |
| Need cron scheduling                                                | No; use `backend: cron`.       |
| Need entirely new scheduling, concurrency, or transaction semantics | Yes; add a Job backend.        |

Minimal shape of a new Job backend:

```python
from .sequential import SequentialJob
from ..core.registry import R


@R.register("my_job_backend")
class MyJob(SequentialJob):
    async def __call__(self, **kwargs):
        # custom scheduling logic
        return await super().__call__(**kwargs)
```

Also ensure the module is imported by `reme/jobs/__init__.py`.
