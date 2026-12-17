---
title: Configuration
description: ReMe configuration files, environment expansion, command-line overrides, and core components.
---

# Configuration

ReMe uses YAML or JSON to describe its Service, Jobs, and Components. The built-in default is `reme/builtin/config/default.yaml`. Select another configuration at startup and apply command-line overrides when needed.

Built-in files starting with `_` are excluded from configuration discovery. Only supervised HTTP workers automatically merge `_managed.yaml` to enable service restarts.

## Precedence

Configuration is merged in this order, with later values winning:

1. `application_defaults` from enabled plugins.
2. The selected file; `default` is used when none is specified.
3. CLI dot-notation overrides.

## Choose a preset

| Start command | Extends | Capabilities | Package |
| --- | --- | --- | --- |
| `reme start config=file_system` | — | File operations, search and index maintenance | `reme-ai` |
| `reme start` or `reme start config=default` | `file_system` | Watch Codex and Claude Code sessions and maintain handoffs, global preferences and project notes | `reme-ai[core]` |
| `reme start config=studio` | `default` | Add the web UI, chat, web search, location and speech | `reme-ai[core,studio]` |
| `reme start config=connector` | `file_system` | Optional local screen capture, disabled by default | `reme-ai[core]` |

`default` and `studio` read local logs in `~/.codex/sessions` and `~/.claude/projects`. Set `REME_CODEX_SESSIONS` and `REME_CLAUDE_PROJECTS` to change those roots. The first run skips previously completed turns. The agents send selected conversations to the configured model. Check `LLM_BASE_URL`, `LLM_MODEL_NAME` and `LLM_API_KEY` before starting. Choose `file_system` for file operations alone.

To load a custom file, run `reme start config=/absolute/path/to/app.yaml`. Managed workers inject the restart Job from `_managed.yaml` separately.

`config` accepts a built-in name or a `.yaml`, `.yml`, or `.json` file. Overrides are deep-merged, so changing `service.port` preserves sibling service settings.
The optional `cookbook` variant extends `default` and composes the separately installed Auto Fin, Daily Paper, and
DingTalk plugins. It requires the three DingTalk application credential environment variables before configuration
loading. It also enables `text-embedding-v4` vector retrieval, uses AgentScope with
`${LLM_MODEL_NAME:-qwen3.8-max}` by default, and runs the DingTalk bridge through Claude Code with the same
`LLM_MODEL_NAME` and `LLM_API_KEY`.

Run `reme help` from another terminal to see Jobs and CLI aliases on the default service. The CLI discovers the running configuration.

## CLI values

Arguments use `key=value`; leading `-` or `--` is accepted:

```bash
reme start --service.port=8181 --service.web_enabled=false
```

Values support null, booleans, numbers, JSON arrays and objects, quoted JSON strings, and plain strings. Numeric-looking values with leading zeroes, such as `007`, remain strings, as do `nan`, `inf`, and `Infinity`. Quote values such as `"true"` in JSON when they must remain strings.

## Environment variables

Configuration recursively expands:

```yaml
api_key: ${LLM_API_KEY}
base_url: ${LLM_BASE_URL:-https://example.com/v1}
```

`${VAR}` fails when undefined; `${VAR:-default}` uses its fallback. ReMe also searches for `.env` from the command's working directory through at most five parents.

Keep secrets in `.env` or the process environment, never in committed configuration.

## Application fields

| Field | Default | Purpose |
|---|---|---|
| `app_name` | `ReMe` | Display name |
| `workspace_dir` | `.reme` | User-owned workspace root, normalized to an absolute path |
| `index_dir` | `indexes` | Rebuildable indexes and graphs |
| `agent_dir` | `reme_agents` | Agent working directories |
| `storage_dir` | `storage` | Storage backend data |
| `auto_memory_dir` | `auto_memory` | Handoffs organized by source and session |
| `dream_global_dir` | `dream_global` | Global preferences and topic notes |
| `resource_dir` | `resource` | External resources |
| `daily_dir` | `daily` | Daily memory |
| `digest_dir` | `digest` | Consolidated long-term memory |
| `project_dir` | `project` | Project overviews and details |
| `timezone` | System timezone, falling back to `Asia/Shanghai` | IANA timezone used for dates and cron jobs |
| `language` | empty | Default language for LLM interactions. The packaged ReMe skill, initial Context Agent tasks and batch instructions use Chinese for `zh` and its variants (e.g. `zh-CN` or `zh_TW`), and English otherwise. Existing `TASK.md` files are preserved. |
| `plugins` | `[]` | Installed plugins enabled for this Application |
| `service` | HTTP | Service configuration |
| `jobs` | default Jobs | Job configurations by name |
| `job_history_limit` | `100` | Completed executions retained per Job in application memory; running records are always retained |
| `components` | defaults | Components grouped by type and name |

Subdirectories are relative to the workspace. Built-in index sources (`source_dirs`) and file tool grants can reference directory settings. With `daily_dir: notes/today`, the list entry `daily_dir` resolves to `remefs://notes/today`. Explicit `remefs://` paths stay fixed. Keep ordinary note directories separate from transcripts, handoffs, global memory and private state to prevent overlapping grants. Overrides replace entire lists. An empty grant list (`[]`) grants no access of that kind.

When `timezone` is omitted, ReMe uses a valid IANA name from `TZ` or detects the system's IANA timezone at startup.
Set `timezone: Asia/Shanghai` to keep the previous default across machines. An explicit `timezone: null` resolves local rules from `TZ` or the host's native timezone configuration. Cron jobs, collectors, daily notes, and retention dates share these rules.
Set `TZ` to an IANA name such as `America/New_York`, or leave the variable unset. Empty values, invalid names, POSIX rule strings, and file paths raise an error when ReMe resolves the process timezone.

## Project working directories

The default preset initializes `project_context_agent`. Its `projects` mapping assigns each project a list of absolute working directories. The default `{}` matches nothing. This example groups two directories under `reme`.

```yaml
extends: default
components:
  context_agent:
    project_context_agent:
      projects:
        reme: [/work/ReMe2, /work/ReMe3]
        axon: [/work/Axon2]
```

The agent matches the original working directory against each configured root and its descendants. The deepest matching root wins. Assigning the same root to two projects fails initialization. Restart after editing the configuration. Matching uses the working directory of each turn and grants no access to those directories. Run `reme list_projects` to inspect the effective bindings.

## File storage

`components.file_system.default.storage` selects a component name from `components.storage`.
The default is `local`. To switch, uncomment the desired component in a copy of `file_system.yaml`,
select its name in `storage`, and comment out unused components. Switching leaves existing files in place.

| Component | Location of `remefs://daily/a.md` |
| --- | --- |
| `local` | `daily/a.md` in the local workspace |
| `sqlite_default` | A file in `storage/sqlite/sqlite_default.db` in the local workspace |
| `ssh_default` | `daily/a.md` under the remote `path` via SSH commands |
| `sftp_default` | `daily/a.md` under the remote `path` via the SFTP subsystem |

Install `reme-ai[core]` locally for both backends. Neither requires Python or ReMe on the remote host.
SSH needs a POSIX shell and GNU or BSD file utilities. SFTP runs without a shell and requires POSIX rename support
to replace existing files. Create a dedicated absolute directory without symlinks first. Restrict the account to this
directory and avoid concurrent external writers. SFTP v3 has second-resolution timestamps and can miss same-size
external changes within one second.

Set `host` to `user@hostname` or an SSH config alias. Optional fields include `port`, `identity_file` and `known_hosts`.
Verify the host key first. Each request defaults to `timeout_seconds: 30`. After a disconnect, check the remote
files before restarting the service. Indexes and workspace locks stay local.

To use an existing remote ReMe service, run `reme shell host=server port=2333 cmd="cat remefs://daily/a.md"`.
This port belongs to ReMe. Specifying only `--port` keeps the configured client host.

## Restrict Python file operations {#python-files}

This preset lets `reme python` read from `daily` and `digest` and write only to `digest`. It supports searching notes and generating the handoff.

```yaml
extends: file_system
components:
  file_system:
    default:
      python:
        exposed_ops: [cat, head, tail, sed, stat, grep, tee]
jobs:
  python:
    steps:
      - backend: fs_python_step
        file_system: default
        read_paths: ["remefs://daily", "remefs://digest"]
        write_paths: ["remefs://digest"]
        ops: [cat, head, tail, sed, stat, grep, tee]
        commands: [cat, head, tail, sed, stat, rg, tee]
```

`exposed_ops` sets the maximum set of Python methods. Step `ops` can narrow that set. Omit it to inherit the set or use `[]` to disable all file methods. Command-backed methods also require the corresponding entry in `commands`. In particular, `reme.grep()` requires `rg`. To allow patches, add `apply_patch` to both method lists.

These rules govern Python scripts. Standalone `shell` and `apply_patch` Jobs have their own path grants. Shell `python -c` uses the intersection of the shell and Python grants. Start a new session after changing permissions.

## Enabling jobs

`jobs.<name>.enabled` defaults to `true` for all Job types. Disabled jobs retain their configuration but do not
start, expose service interfaces, or accept calls through `Application.run_job()` / `run_stream_job()`.
For example, disable ReMe's Dream cron when a host plugin owns the schedule:

```bash
reme start jobs.dream_cron.enabled=false
```

Restart the service to apply the override. The separate `auto_dream` API remains available, and other jobs continue running.
`enable_serve` independently controls service exposure: `enabled=true, enable_serve=false` keeps a Job available for
local calls. Background Jobs stay internal. Cron Jobs are private by default.

`jobs.<name>.enable_tool` controls MCP and embedded agent registration. It defaults to `true`. The default configuration uses `reme shell` and `reme apply_patch` for text files. Studio adds `/read` and `/write` for the editor with `enable_tool: false`. Neither `job_tools` nor `service.jobs` overrides this switch. Start a new session after changing the tool list.

`jobs.<name>.track_execution` defaults to `true` for background/cron Jobs and `false` for base/stream Jobs.
Set it explicitly to override either default, for example `reme start config=studio jobs.chat.track_execution=true`.
Execution records are memory-only and disappear when the Application is recreated. `job_history_limit=0` retains only
running executions. See [Job execution status](./operations.md#job-execution-status) for queries and step paths.

## Cron initialization

Cron runs optional `init_steps` once in the background at startup. The `cron` timer and `wake_on` events run `steps`. Both lists may contain the same Steps. This Job records the version at startup and checks health daily at 03:00 in the application time zone.

```yaml
service:
  backend: http
jobs:
  nightly_check:
    backend: cron
    cron: "0 3 * * *"
    enable_serve: true
    init_steps:
      - backend: version_step
    steps:
      - backend: health_check_step
```

A manual call runs one phase and leaves the next trigger unchanged. Omit `phase` or pass `scheduled` to run `steps`. Pass `init` to run `init_steps`. Missing initialization Steps, an invalid phase or another active run of this Job returns a failure. Cron reserves `phase` and removes it before passing arguments to Steps.

| Entry point | Regular run | Initialization |
| --- | --- | --- |
| HTTP | `POST /nightly_check` with `{}` | `POST /nightly_check` with `{"phase":"init"}` |
| MCP | `reme_nightly_check` with `{}` | `reme_nightly_check` with `{"phase":"init"}` |
| Service CLI | `reme nightly_check` | `reme nightly_check phase=init` |
| Python | `await app.run_job("nightly_check")` | `await app.run_job("nightly_check", phase="init")` |

Enable HTTP, MCP and service CLI calls with `enable_serve: true` and include the Job in `service.jobs` if configured. For one local invocation, use `reme start config=example.yaml job=nightly_check phase=init` with the service stopped. This mode skips automatic Cron scheduling and can run a private Job.

Jobs with the same `lock_group` wait for one another throughout a run. Timers and retry delays leave the lock free. The default index Jobs share `lock_group: indexes` so refresh can apply queued changes after reconciliation.

The supervisor retries startup failures with backoff until a run succeeds. With `supervisor: false`, the task exits on startup failure. Scheduled failures are logged and the next trigger still runs. Each run gets fresh Steps and a fresh context. Waiting creates no record. Steps should tolerate retries.

A Step returning `success=False` allows later Steps to run before the shared response is checked. An exception interrupts the run. The built-in `reconcile_indexes` Job collects failures across all three indexes. The `refresh_indexes` Job batches change notifications and periodically drains the queue.

### Session collection and processing

In `default`, `watch_codex` and `watch_claude` deliver session references to the recipients in `agent_names`. Each Context Agent uses its namesake Inbox and that Inbox’s file system. One `run_context_agent_step` takes a batch, prepares the target and runs the agent. It acknowledges the batch when the reply status is `completed`. Scheduled `reconcile_indexes` runs also clean up copied images and transcripts after `image_ttl_days` (7) and `session_ttl_days` (90), respectively. Set either value to `null` to keep those copies indefinitely.

## LLM

The default LLM uses an OpenAI-compatible interface:

```yaml
components:
  as_llm:
    default:
      backend: openai
      model: qwen3.7-plus
      context_size: 200000
      credential:
        api_key: ${LLM_API_KEY:-}
        base_url: ${LLM_BASE_URL:-}
```

Built-in registrations include `openai`, `anthropic`, `dashscope`, `deepseek`, `gemini`, `moonshot`, `ollama`, and `xai`. Their detailed model fields follow the corresponding AgentScope wrappers.
For Gemini chat or embeddings, install `agentscope[model-gemini]==2.0.13`; this extra requires `google-genai>=3.3.0`.

File operations, BM25 search, wikilink traversal, and `proactive_read` do not require an LLM. Evolution workflows such
as `auto_memory`, `auto_resource`, `auto_dream`, and proactive refresh do.

## Web search

With `reme-ai[core]` installed, `dashscope_search` calls `qwen3.8-flash` through the DashScope SDK, independently of LLM settings.
Set the key and start the service in one terminal:

```bash
export DASHSCOPE_API_KEY=sk-xxx
reme start config=studio
```

From another terminal, call `reme dashscope_search query="Latest Qwen models"`.
A missing key does not prevent service startup; calls to this Job return a failure.
The result's `search_info.search_results` preserves provider source fields; `content` is separate model-generated text.
Page bodies and snippets are not guaranteed. See `reme/builtin/config/studio.yaml` for the model, search strategy, and timeout.

## Decision Model Configuration

`as_decision_model` is a provider-independent interface for probabilistic decisions. The current `agentscope` adapter
calls the TypeSafe API through AgentScope `2.0.13`. It evaluates named binary, choice, or score questions against shared text or a JSON object.

The following examples require a historical release with the `decision` extra. This release does not provide it.

| Environment variable | Default | Purpose |
|---|---|---|
| `DECISION_MODEL_BACKEND` | `agentscope` | Decision model backend |
| `DECISION_MODEL_NAME` | `null` (adapter default) | Model name or alias |
| `DECISION_MODEL_API_KEY` | Empty | TypeSafe API key, required for decision requests |
| `DECISION_MODEL_BASE_URL` | `null` | Optional API URL; empty values use the SDK default |

To enable a component:

```yaml
components:
  as_decision_model:
    default:
      backend: ${DECISION_MODEL_BACKEND:-agentscope}
      model: ${DECISION_MODEL_NAME:-null}
      credential:
        api_key: ${DECISION_MODEL_API_KEY:-}
        base_url: ${DECISION_MODEL_BASE_URL:-null}
      timeout: 30
      max_retries: 2
      retry_delay: 0.5
```

`timeout` is the per-request timeout in seconds; `max_retries` counts retries after the initial request; `retry_delay`
is the initial backoff in seconds. Configure these fields through YAML or CLI overrides. The SDK performs retries.

The `decision_demo` configuration uses `extends: default` to inherit the HTTP/MCP service, components, and Jobs,
then adds a decision model and a service-exposed `decide` Job. The default background tasks also start. First start the service
in one terminal:

```bash
export DECISION_MODEL_API_KEY=your-typesafe-api-key
reme start config=decision_demo \
  components.as_decision_model.default.timeout=15
```

Then call it from another terminal; the client discovers the running service configuration:

```bash
reme decide state="My account was charged twice. Please help urgently."
```

Calls send the state and questions to TypeSafe. Omitting `questions` evaluates urgency, customer-support routing, and
priority together. You can replace the demo questions completely and pass a JSON object as state:

```bash
reme decide \
  state='{"request":"My account was charged twice","channel":"email"}' \
  questions='{"urgent":{"type":"binary","instructions":"Does this need urgent attention?"}}'
```

Question types are `binary`, `choice`, and `score`. Binary questions accept optional `criteria.true` / `criteria.false`
descriptions. Choice questions require a non-empty `criteria` object mapping category names to descriptions or `null`.
Score questions require a non-empty ordered list of descriptions, starting at score zero. Each question can include
`instructions`. Explicit empty questions fail validation instead of selecting the demo defaults.

`reme decide` displays the standard Response JSON, with the decision result under `answer`, including `model`, `content`,
`usage`, response identity, and timing information. Answers preserve probabilities and
confidence and are keyed by question name; integer score-distribution keys become strings in JSON. The Step also writes
`context.data["decision_result"]` for subsequent Steps in that request, without automatically writing memory files.
SDK errors follow BaseJob's `success=false` contract.

Use `decision_demo_step` in your own Job and select a named component with the Step setting `as_decision_model: <name>`.
Implement `BaseAsDecisionModel` and register a backend to add another provider. Jobs select a component by name;
they do not select a provider directly. The current adapter uses AgentScope classifier question and answer schemas.
See `reme/components/as_decision_model/` for the interface. A null `model` uses the adapter default.

For tool-history compaction, start `reme start config=decision_compaction` and call `reme compact_context` from another
terminal with `messages` and any protection or budget options. It uses the same decision model interface and returns
a proposed snapshot; the caller owns archiving and applying it. Request token budgets are estimates with overhead
headroom, independent of the host model tokenizer.

See [Context compaction with decision models](./context_compaction.md) for the strategy, SVG walkthrough, and live integration cases.

## Speech recognition and synthesis

Set `DASHSCOPE_API_KEY` and enable either or both speech Jobs. Both are disabled by default.

```bash
reme start config=studio jobs.asr.enabled=true jobs.tts.enabled=true
```

From another terminal:

```bash
reme tts text="Hello from ReMe."
```

`asr` accepts Base64 `audio`, `audio_format` (`wav`, `mp3`, `pcm`, or `opus`), and optional `sample_rate`.
Its answer is the recognized text; silence returns an empty string. `tts` returns Base64 `audio`, `format`,
`sample_rate`, and `is_last=true` inside the standard response answer. Provider failures return `success=false`.

Select components through Step settings `asr: <name>` and `tts: <name>`. Configure model, voice, provider `parameters`,
and timeout under `components.asr` and `components.tts`. Missing credentials do not prevent startup.
DashScope speech uses its native `/api/v1` base URL, separately from OpenAI-compatible LLM endpoints.

Implement `BaseASR.transcribe` or `BaseTTS.stream` to add a backend; `BaseTTS.synthesize` collects the same stream.
Components exchange audio bytes; Steps handle Base64 transport. Capture and playback belong to the client.
See `reme/components/asr/`, `reme/components/tts/`, and `reme/schema/speech.py` for the contracts.

## Embeddings

Vector retrieval is disabled by default. Credentials alone do not enable it: configure `as_embedding`, `embedding_store`, and connect the store to `file_store`.

```yaml
components:
  as_embedding:
    default:
      backend: openai
      model: text-embedding-v4
      dimensions: 1024
      credential:
        api_key: ${EMBEDDING_API_KEY}
        base_url: ${EMBEDDING_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}
  embedding_store:
    default:
      backend: local
      as_embedding: default
  file_store:
    default:
      backend: local
      embedding_store: default
      keyword_index: default
      file_graph: default
```

Rebuild the embedding index after changing the model or dimensions.

Configure Remy and Proactive Runtimes under `components.agent_runtime`; use `components.agent_manager.default` to select the managed background identities. Each Runtime owns its Inbox and Outbox. See [Proactive Runtime](./services.md#proactive-runtime).

## Service and Jobs

`components` defines reusable capabilities, `jobs` composes Steps, and `service` selects the host. Built-in service backends are `http` and `mcp`. Plugins can register others. Omit `service.jobs` to publish eligible Jobs or set it to `[]` to publish none. Use `reme start job=version` for a one-shot run.

Minimal HTTP configuration:

```yaml
service:
  backend: http
  host: 127.0.0.1
  port: 2333
  web_enabled: true
  mcp_enabled: true
  mcp_path: /mcp
```

Set the [CLI alias](./reference/cli.md#cli-aliases) `recall: search` to call `search` with `reme recall`. The HTTP path is `/search`, the MCP tool is `reme_search`, and the `service.jobs` allowlist uses `search`.

For embedded agents, set `components.agent_wrapper.default.transfer_dir` to the absolute path of an existing, dedicated directory. Studio also reads `REME_TRANSFER_DIR`. Leave it empty to omit local transfer tools. External agents set their own directory in the [local MCP process](./services.md#file-transfers).

A Job declares a backend, parameter schema, and ordered Steps.

```yaml
jobs:
  example:
    backend: base
    description: Example job
    parameters:
      type: object
      properties:
        text: { type: string }
      required: [text]
    steps:
      - backend: example_step
```

Set `enable_serve: false` to keep a Job internal. Cron Jobs require `enable_serve: true` for service calls.

## Inspect the service

Start the service with `reme start config=studio`, then query its workspace and available Jobs in another terminal.

```bash
reme service_info fields='["workspace_dir","jobs"]'
```

For the complete fields, see `reme/schema/application_config.py`. Defaults live in `reme/builtin/config/default.yaml`. Studio extensions live in `reme/builtin/config/studio.yaml`.
