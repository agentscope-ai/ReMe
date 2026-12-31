# ReMe

Workspace files are the source of truth. Indexes, graphs, snapshots and caches must be rebuildable.
Read the implementation and public schemas before changing behavior. Preserve unrelated working-tree edits.

## Follow the user action

```text
HTTP / WebSocket / MCP / CLI → configured Job → Steps → Components
```

| Location | Responsibility |
| --- | --- |
| `app/src/` | Application, plugin discovery, dependency graph, Jobs, schedules, Tasks, AgentWrapper backends, services and daemon. |
| `reme/core/application/` | ReMe assembly, application settings and base classes for components and Steps. |
| `reme/core/workspace/` | Workspace directories, exclusive ownership and built-in Skill loading. |
| `reme/core/tools/` | Bind workspace grants, transfer directories and batch identity to the current invocation. |
| `reme/core/services/` and `reme/__main__.py` | CLI entry point, file transfers and result rendering for the CLI, HTTP, MCP and agent tools. |
| `reme/builtin/` | Select plugins in presets and ship the localized Skills. |
| `reme/plugins/file_system/` | The independent File System layer owns storage, indexes, summary queries, file operations and transfers. |
| `reme/plugins/context/` | The Context Layer owns connectors, inboxes, resource stores, Skills and memory agents. Its manifest registers implementations without starting collectors or agents. |
| `plugins/auto-finance/` | Separately distributed connector and message agent requiring `context`. Use `plugins/auto-finance/finance.yaml` for the standalone deployment. |
| `reme/core/schema/` | Host contracts for paths, errors, file transfers, validation and rendered images. |
| `reme/plugins/file_system/schema/` | Storage, document, graph and file tool contracts owned by the File System. |

Keep `app/src/` independent of `reme/core/` and plugins. Build and release it separately as `reme-app`.
Use `reme_app.BaseComponent` for reusable components. The ReMe subclass adds `workspace_dirs`.
SDKs resolve their storage root with `agent_root` in `reme_app.core.agent_sessions`.
Use local module paths in the manifest. Keep imports within the plugin or its dependencies. The
File System can query saved summaries without importing any Context Layer implementations.
Follow `shell` from `reme/plugins/file_system/plugin.yaml` to `fs_shell_step`. The Step declares a `Ref`
to the single FileSystem, which uses the storage selected under `refs`. Keep business rules behind the Job.
The two built-in plugins are `file-system` and `context`. The latter depends on the former. Use
`'plugins=["file-system"]'` for files alone. The `default` preset adds the model and three memory agents.
Setting only `plugins` registers implementations and their manifest defaults. Application presets
own named instances, explicit `refs.recipients`, Jobs and schedules for Context.
Bind the authenticated caller before dispatch to an SDK. Revoke the tool grant when the turn ends.
Declare fixed HTTP and WebSocket paths under `/api/` in `Application.register_routes` and keep wire
formats in the application. Route handlers call authorized Jobs through `call` or `stream`.

## Runtime rules

- Use `async with ReMe(plugins=["file-system"]) as app` and `await app.call("version")` for embedded use.
  `reme run 'plugins=["file-system"]' version` runs locally. `reme version` calls a running service.
  Use `reme plugin list` for installed entries and `reme config check` for the resolved application.
- Register implementations with `@register` in the module that defines the class. Declare direct plugin
  dependencies in `requires`, modules in `backends` and component, Job or schedule definitions in `defaults`.
  Use short names for definitions, references and overrides. Names must be unique within each kind.
  Put options in `settings` and references in `refs`. Check the owning provider before granting special access.
- Use `Ref` for fixed dependencies. For dynamic selection, use `component_names(kind)` and
  `await component(kind, name)` on the host or context. Read `self.paths` and `self.logger` from component
  startup onward. Declare component options in a `Settings` model and read them through `self.settings`.
  Inherit the component constructor (`name`, `backend`, `settings`, `refs`). Initialize local state in
  `_init()` and use dependencies from `_start()` onward. Standalone callers pass running instances in
  `refs` and keep ownership. Start dependencies first and close in reverse, including after failure.
  Steps use `input_model` and `execute(self, ctx)`. Read `ctx.request`, share `ctx.values` between Steps,
  write diagnostics to `ctx.metadata` and return the answer. Use `await ctx.emit(data)` for stream events.
- `enabled` controls execution and `expose` controls external visibility. HTTP uses `POST /jobs/{name}`.
  The service token protects all exposed Jobs. Scheduled work calls Jobs from `schedules`.
  Keep agent and project management separate. Use `reminder_inbox` for recipients and `reminder_outbox`
  for senders in active batches. Only acknowledge an inbox after all required reads and writes succeed.
- Parse `remefs://` via `RemePath`. Intersect grants in file Steps and FileSystem, use Storage for I/O,
  and pass only authorized input to Rust. Preserve containment, limits, atomic writes and version checks.
  Each shell starts independently. Only explicitly authorized local tools can select machine paths.

## Test cost

- Cover input variants at the smallest layer that owns the behavior. Use real Jobs for wiring,
  permissions, persistence and recovery. Multiply cases across backends only when the backend matters.
- Within one test, use `restart(app)` from `tests/unit/native_cases.py` after closing an app with unchanged
  configuration. Rebuild from source when testing configuration, discovery or a real process restart.
  Keep live components and writable workspaces isolated between tests.
- Compare affected tests before and after with `--durations=20`. Check total time across parameter cases
  and explain material increases in the PR. Keep timing observations out of correctness assertions.
  Limit installed-wheel checks to packaging and public entry points.

## Delivery

The ReMe 0.5 release defines the public contract. Implement only the current design.
Do not add compatibility aliases, fallback paths or migrations for versions before 0.5.

Migrate callers, configuration, registration, tests and docs together. Remove obsolete paths. Keep secrets,
runtime state and build output out of commits. Use isolated workspaces and mock external providers.

- Use Python 3.11+ and `python -m pip install -e ".[core,dev]"`. Refresh the editable install when dependencies, package mappings or plugin entry points change.
- Run focused tests as you work and parallelize independent checks.
  Test the framework in a separate environment following [its development guide](app/README.md#development). ReMe resolves `reme-app` and `reme-engine` from the package index.
  Before delivery, run `pre-commit run --all-files` and the full suite once with
  `python -m pytest tests/unit tests/integration tests/docker -q --tb=short --durations=20`.
- For built images, run `python tests/docker/smoke_image.py --image reme:smoke`.
- Check moved packages in an installed wheel outside the checkout. Verify resources, CLI, HTTP and MCP.
  Exercise a stand-alone file workspace and the default memory agents separately. Install
  `./plugins/auto-finance` and run `python -m pytest plugins/auto-finance/tests -q` for the independent plugin.
- Use the published engine pinned in `pyproject.toml`. For engine changes, follow the
  [engine workflow](.github/workflows/_build-engine.yml) and the [Rust guide](engine/README.md).
  Run the native suite in `engine/tests/native` and test the matching wheel in `engine/tests/python` in isolation.
  Keep English and Chinese guides in sync. Follow the [site checks](github-pages/README.md#validate-and-publish).
