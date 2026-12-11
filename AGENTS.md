# AGENTS.md

## Design Principles

ReMe is a local-first, file-native memory system for agents.

- User-owned workspace files are the durable source of truth. Indexes, catalogs, graphs, caches, and generated metadata
  must be rebuildable from their sources.
- Prefer transparent formats, predictable behavior, and explicit ownership. Preserve user control over workspace paths,
  configuration, and service boundaries.
- Keep changes small and testable. Preserve unrelated working-tree changes and add dependencies only when they serve a
  concrete repository need.
- When sources disagree, follow current code and public Pydantic schemas, then tests, then CLI behavior and built-in
  config, then documentation. Use these sources to resolve ambiguity. Ask the user only when an unresolved choice would
  materially change a public contract, user data, or an external system.

## Backend Architecture

| Layer | Responsibility |
| --- | --- |
| Component | Own a long-lived capability, its dependencies, and any shared state that needs a dedicated lifecycle. |
| Step | Validate request data and perform one part of a workflow using the request's `RuntimeContext`. |
| Job | Compose registered Steps in the relevant configuration and run them through the application lifecycle. |
| Service | Expose eligible Jobs through CLI, HTTP, or MCP using the transport's shared conventions. |

Prefer the standard Job path for JSON APIs and MCP tools so both transports use the same validation and operation.
Use a dedicated route when the transport requires behavior the Job interface cannot represent, such as multipart upload.
Respect `enabled`, `enable_serve`, and the service Job allowlist. Background Jobs stay internal. MCP also skips
Stream Jobs.

### Registration and Lifecycle

- Components and Steps have a non-`BASE` `component_type` and register with `@R.register("backend")` or
  `R.register(Class, "backend")`. Import their packages through `reme/components/__init__.py` or
  `reme/steps/__init__.py` so the application registry discovers them. Update registration, config, and focused
  validation together.
- `Application` validates config through `ApplicationContext` and assembles the service, configured Components,
  and Jobs. Components start in dependency order. Missing required dependencies and cycles fail explicitly.
  Optional dependencies may resolve to `None`.
- Jobs start after Components in this order: Base, Stream, Background, Cron. Shutdown closes started resources in
  reverse order and then shuts down the optional thread pool. Failed startup closes resources already started.
- `BaseComponent.start()` and `close()` are lock-protected and idempotent. A Component owns and closes dependencies it
  creates through a standalone `default_factory`. Keep async clients, tasks, executors, and services under this lifecycle.

### Requests and State

- `BaseJob` resolves Step classes at startup and creates fresh instances for each call. Call-time kwargs override Job
  defaults. Step fields and `self.kwargs` belong to that invocation.
- Sequential and dispatched Steps share the same `RuntimeContext` and `Response`. Put inputs and intermediate values
  in `context.data`. Put request output in `response.answer`, `success`, and `metadata`. Input and output mappings
  copy keys within `context.data` and ignore missing sources.
- `Ref` resolves dependencies from Step kwargs, then the current `RuntimeContext`, then the named application
  Component. The cache belongs to the Step instance and is cleared before each call.
- Base Jobs turn uncaught Step errors into `Response(success=False)`. Stream Jobs emit an error chunk and always
  finish with `DONE`. Background Job errors reach the supervisor.
- Use namespaced `app_context.metadata` keys for application-lifetime state and guard mutable values against concurrent
  access. Use a typed context field or Component when shared state becomes a stable contract or needs its own lifecycle,
  locking, or persistence. The search and draft helpers use Step kwargs for tool state only in standalone calls and
  tests without an `ApplicationContext`.

## Configuration and CLI

- Use `reme ACTION key=value ...`. A leading `-` or `--` is accepted. Nested overrides use dot notation. Values
  support null, booleans, numbers, JSON collections, and quoted JSON strings. Leading-zero numeric-looking values,
  `nan`, and `inf` remain strings.
- `config=<name-or-path>` selects a discovered name or a YAML or JSON file. With no explicit config, ReMe loads
  `default` when available. Config files recursively expand `${VAR}` and `${VAR:-default}`. An unset variable
  without a default is an error. CLI and config overrides deep-merge over the loaded file.
- For service usage, document `reme start config=<name-or-path>` in one terminal and `reme <job-name>` in another.
  Label `reme start job=<name> ...` as one-shot CLI execution. It uses the normal application lifecycle and remains
  available for Jobs private to the service.
- Other actions select a client from the running service configuration when discoverable, with local config as the
  fallback. Keep client selection arguments separate from the Job payload.

## Workspace and File Safety

- `ApplicationConfig` expands and normalizes `workspace_dir` to an absolute path. Startup creates the workspace
  and its configured metadata, session, memory-session, resource, daily, and digest directories. `session_dir` is
  workspace-relative, with standard transcripts under `{session_dir}/dialog`.
- Resolve file-operation paths inside the workspace through the existing file steps and stores. Reject home-relative
  paths and traversal escapes. Invalid `_allowed_paths` restrictions fail closed.
- Preserve per-path locking, encoding detection, byte limits, truncation, and optimistic `expected_mtime` checks.
- Use `tmp_path` or another isolated workspace for tests. Rebuild derived state from source files when repairing
  indexes. Preserve user memory during repairs and tests.
- Keep runtime state, logs, indexes, caches, credentials, `.env` files, benchmark outputs, and generated Studio
  distributions outside commits.

## Repository Map

- CLI and config entry points are `reme/reme.py`, `reme/config/config_parser.py`, `reme/config/default.yaml`,
  and the named variants under `reme/config/`. Public and config schemas live under `reme/schema/`.
- Application assembly, contexts, and the registry live under `reme/core/`. The registry provides a frozen
  built-in template and an application-local factory.
- Backends and workflows live under `reme/components/` and `reme/steps/`. Job and service backends are in
  `reme/components/job/` and `reme/components/service/`. Proactive runtime, Inbox, Outbox, and AgentManager
  are in `reme/components/proactive/`. Remy workflows, tools, Connectors, and scheduling are in
  `reme/steps/proactive/`.
- Shared helpers live in `reme/utils/`. Use `files/` for filesystem primitives, `documents/` for parsing and
  links, and `file_sandbox/` for platform-specific sandboxed execution.
- `reme_studio/` contains Desktop, Web, Mobile, the React Workbench, and the shared client. Android and iOS native
  projects live under `mobile/`. Releases use `reme/_version.py`. Frontend changes go in Studio source. The publish
  workflow builds `web/dist-static` and stages it under `web/python/src/reme_studio/static`.
- `plugins/` contains installable extensions. `integrations/` contains the self-contained DSH and OpenClaw plugins
  and the Claude Code and Hermes Agent adapters. `skills/` contains standalone skills, including `reme_memory`.
  `benchmark/` and `cookbook/` contain evaluations and examples.
- `docs/` holds canonical guides, theme, and figures. `github-pages/` builds the site and generates the Job
  reference from `reme/config/default.yaml`. Edit the sources and treat `.generated/` and `dist/` as disposable.

## Development and Validation

ReMe requires Python 3.11 or newer. Install the editable development environment with:

```bash
pip install -e reme_studio/web/python -e ".[dev,core]"
```

Before changing behavior, inspect the adjacent code, schemas, built-in config, and focused tests. Follow existing async
and typing patterns. Preserve CLI flags, config keys, workspace layout, serialized schemas, endpoint shapes, streaming
termination, and service interfaces where practical. When a contract changes, update code, schemas, defaults, tests,
and concise documentation together. Document intentional migrations and link to implementation details.

- Start with `pytest tests/unit/path/to/test_file.py -v`. Broaden according to risk with
  `pytest tests/unit -q --tb=short`.
- Mock network, model, and subprocess boundaries in unit tests. Run credentialed or externally mutating integration
  tests only when the task requires them and the environment is supplied or authorized.
- Run `pre-commit run --all-files` for repository formatting and lint. Black targets Python 3.11. Black and Flake8 use
  120-character lines.
- For Studio changes, use Node 22.13+ from `reme_studio/` and run the relevant checks among `npm run format:check`,
  `npm run typecheck`, and `npm test`.
- For docs or theme changes, run `npm test` and `npm run build` from `github-pages/`.
- Report what passed and which relevant checks were skipped.

Plain `pytest` discovers `tests/unit`, including standalone Python plugin and benchmark cases marked `external_plugin`.
The Python CI matrix covers core behavior and agent harness integrations, including Hermes, Claude Code and Codex.
Run `pytest -m external_plugin` locally for the marked cases.
OpenClaw and DSH run their own CI on changes to their integrations or workflows.
The hosted Studio job includes its Gradio dependencies. Engine CI tests the crate and its own wheels.
Docker image smoke tests and isolated wheel installation checks validate packaged artifacts. Keep tests
focused on behavior and avoid copying dependency pins, source text, or historical repository layouts into assertions.
