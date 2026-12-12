# AGENTS.md

ReMe is a local-first, file-native memory system for agents. User-owned workspace files are the durable source of
truth. Keep indexes, graphs, snapshots and caches rebuildable from those sources.

- Inspect the current implementation and public Pydantic schemas first, then focused tests, CLI behavior, built-in
  configuration and documentation. Ask only when an unresolved choice materially affects a public contract, user
  data or an external system.
- Preserve unrelated working-tree changes. Keep changes focused and testable. Add dependencies only for a concrete
  need. Follow the surrounding async and typing conventions.
- Preserve public Job names, request and response shapes, CLI behavior and workspace data unless the task changes
  them. Migrate callers, schemas, registration, configuration, tests and documentation together. Remove superseded
  code after checking imports, registry names, YAML references, entry points and packaged resources.

## Where a change belongs

Start with the user action. If switching from HTTP to CLI would still require the work, put it behind the Job.

```text
CLI / HTTP / MCP → Service → configured Job → Steps → Components
```

| Question | Owner |
| --- | --- |
| How does a caller send input or receive output? | Service handles transport, authentication, framing and presentation. Clients call a running service. |
| Which actions run, in what order and with which defaults? | A Job in YAML selects an execution backend and lists its Steps. |
| What must happen for this request? | A Step validates business input, uses the selected capabilities and writes the response. |
| Who owns a reusable capability, its resources and state? | A Component provides a contract and one or more registered backends. |
| How are applications assembled and calls executed? | Core owns registration, dependency resolution, contexts, visibility and lifecycle. |
| Who owns process state, discovery and restart handoff? | Daemon owns the worker, supervisor and launch state. |

For example, follow `dashscope_search` in `reme/config/default.yaml` to `web_search_step` in
`reme/steps/search/web_search.py`. The Step declares `search = Ref(BaseSearch, ComponentEnum.SEARCH)`.
Its `search: default` selects `components.search.default`, whose `backend: dashscope` selects
`reme/components/search/dashscope.py`. Change query validation in the Step and provider logic in the Component.
Workspace retrieval uses the separate `search` Job.

## Python package layout

Keep exactly four files at the root of `reme/`. Use `__init__.py` for public exports and built-in registration,
`_version.py` for the release version, `constants.py` for shared constants and `reme.py` for CLI dispatch.
Keep the rest in these nine directories.

| Directory | Contents |
| --- | --- |
| `components/` | Capabilities and their private dependencies. Job, Service and Client backends also live here. |
| `config/` | `arguments.py` parses CLI values, `environment.py` handles variables, `loader.py` resolves configs and `start.py` translates startup arguments. Keep YAML here. |
| `core/` | Application assembly, component lifecycle, dependencies, registry, entry points, contexts and Job scope. |
| `daemon/` | Process discovery, launch management, worker and supervisor. |
| `enumeration/` | Shared enums, including built-in component types. |
| `plugin/` | Plugin manifests, loading, activation and local management commands. |
| `schema/` | Public data structures, validation models, configuration and serialized contracts. |
| `steps/` | `base_step.py` and request logic grouped by capability. |
| `utils/` | Shared primitives. Prefer one module per capability, such as `logging.py`, `encoding.py` or `concurrency.py`. |

Give each configurable component type a `base.py` contract and at least one concrete implementation, such as
`storage/local.py` and `storage/sqlite.py`. Grouping directories such as `agent/`, `index/` and `speech/` can
contain several types. Keep SDK adapters, prompts, skills, executors and helpers beside their sole owner.
Use package initializers for exports and registration. Extract shared code only when callers share the same
behavior, error handling and access rules.

## Adding or changing a Job

1. Reuse existing capabilities. A Step can read the application context or call a daemon operation directly.
   Create a Component when the application needs to manage a capability's dependencies, resources or shared state.
2. Register concrete implementations with `@R.register("backend")` or `R.register(Class, "backend")`. Set or inherit
   a non-`BASE` component type. Import built-ins through `reme/components/__init__.py` or `reme/steps/__init__.py`
   before the registry freezes. Plugins register against an application-local copy.
3. Configure the Job's parameters, defaults, backend and Steps in the owning YAML. `default.yaml` extends
   `file_system.yaml`. Use `backend: base` for a sequential request, `stream` for incremental output, `background`
   for a supervised loop and `cron` for a schedule. `BaseJob` is abstract. `SequentialJob` implements `base`.
4. Use automatic registration for JSON endpoints and MCP tools. Respect `enabled`, `enable_serve` and
   `service.jobs`. An empty allowlist exposes nothing. Background and Cron Jobs stay internal. MCP also skips
   streams and binary transfers. Use `core/job_scope.py` for visibility, nested intersections and trusted arguments.
5. Keep special transport handling thin. HTTP streams upload bytes to the same `reme_upload` Job used by local CLI.
   A managed worker adds the private `restart_service` Job from `config/overlays/managed.yaml`. The HTTP route sends
   the acknowledgement before handing off the restart. `daemon/launch_management.py` owns the reservation and
   cancellation. Read launch settings through `service_info` with `fields=["launch_config"]`.

## Lifecycle and request state

- Declare Component dependencies with `BaseComponent.bind()`. Required dependencies and cycles fail at startup.
  Optional bindings can resolve to `None`. The creator owns standalone dependencies built by `default_factory`.
- Start Components in dependency order, then sequential, stream, background and cron Jobs. Keep startup and shutdown
  idempotent. Release started resources in reverse order, including on failed startup, then close the thread pool.
- Restrict live patches to declared `runtime_fields` and apply them atomically. Use `Application.replace_component()`
  for resource changes. Quiesce callers holding old references. Set `rebuild_on_dependency_change` when a dependency
  supplies snapshots, subscriptions or other startup resources. Prepare replacements before publishing them and
  keep the previous instances usable if preparation fails.
- Resolve Step classes through `core/registry.py` and build fresh Steps per call. Call arguments override Job defaults.
  Sequential and dispatched Steps share one `RuntimeContext` and `Response`. Use `context.arguments` for business
  validation, `context.data` for inputs and intermediate values, and `response.answer`, `success` and `metadata` for output.
- Declare each Step's dependencies with `Ref` from `core/dependencies.py`. Resolution checks Step arguments and the
  request context for instances, then selects a named application Component. Cache only for that invocation.
  Keep application-wide metadata namespaced and guard concurrent access to mutable state.
- Sequential Jobs convert uncaught Step errors into failed responses. Use `StreamJob.stream()` for queue sizing,
  producer cancellation and cleanup. Preserve error chunks and a single terminal `DONE`. HTTP owns SSE and
  heartbeats. Background failures reach the supervisor.

## Configuration and CLI

- Use `reme ACTION key=value ...`. Leading dashes and dotted overrides are supported. Preserve JSON values, quoted
  strings and leading-zero identifiers. `nan` and `inf` remain strings.
- `config=<name-or-path>` selects a named configuration or YAML/JSON file. The default is `default` when available.
  Preserve inheritance, deep merging, `${VAR}` and `${VAR:-default}` expansion. Missing variables without defaults fail.
- Start a service with `reme start config=default` and run `reme version` in another terminal. Client selection uses
  the discovered service configuration, falls back to local configuration and honors explicit connection overrides.
  Keep connection options separate from Job input.
- `reme start job=version` runs once locally through the application lifecycle. One-shot execution can run enabled
  Jobs that are private to the service. Plugin management and process discovery are local CLI actions.

## Workspace and file safety

- `ApplicationConfig` normalizes `workspace_dir`. The application locks the workspace. The configured FileSystem
  prepares writable directories through Storage. Support local and SQLite storage without assuming a host path.
- Use `remefs://` paths for file Job inputs. Parse them through `RemePath`. Keep authorization in the file Steps
  and FileSystem, and storage I/O behind the selected backend. Pass only authorized inputs to Rust computation.
- Narrow `CallScope` with configured grants, session limits and `_allowed_paths`. Fail closed on invalid restrictions.
  Apply the same limits to cached results, transfers and nested operations. Each shell call starts independently.
  Nested Python must use the same FileSystem and the intersection of both grants.
- Preserve path containment, read-only rules, locking, byte limits, encoding, atomic writes and `expected_version`
  conflict checks. Use isolated workspaces for tests. Preserve user files during index repair and recovery.
- Keep credentials, `.env`, logs, runtime state, indexes, benchmark output and generated distributions out of commits.

## Development and validation

Use Python 3.11+ and the engine dependency declared in `pyproject.toml`. Install the editable environment with
`python -m pip install -e reme_studio/web/python -e ".[dev,core]"`.

- Start with focused tests. For cross-layer changes, see `tests/unit/test_runtime_boundaries.py`. Run
  `python -m pytest tests/unit -q --tb=short` for the backend suite. Plain pytest discovers `tests/unit`.
- Select `tests/integration/` and `tests/external/` cases explicitly. Mock external boundaries in unit tests.
  Run credentialed or externally mutating checks only when required and authorized.
- Check each plugin or benchmark's declared dependencies. Test historical versions in separate environments outside
  the checkout. Use `python -I -m pytest -o pythonpath= --import-mode=importlib` with absolute test paths and verify
  the imported ReMe location. Keep historical imports out of the current backend.
- Run `pre-commit run --all-files` for formatting and lint. Black targets Python 3.11. Black and Flake8 use 120 columns.
  Test behavior and public contracts. Report passed, failed and skipped checks.
- For package or resource moves, check `pyproject.toml` and the wheel smoke test in
  `.github/workflows/_build-python-packages.yml`. Install the wheel outside the checkout and verify configuration,
  prompts, skills and affected CLI, HTTP and MCP paths.
- For engine changes, run the checks in `.github/workflows/_build-engine.yml` from `rust/` and test the matching
  Python wheel. For Studio changes, use Node 22.13+ in `reme_studio/` and run the relevant `npm run format:check`,
  `npm run typecheck` and `npm test` checks. Edit Studio source, leaving built assets to the packaging workflow.
- Edit canonical guides in `docs/`. Run `npm test` and `npm run build` from `github-pages/` for documentation changes.
  Treat `.generated/` and `dist/` as disposable. Keep standalone extensions in `plugins/`, platform adapters in
  `integrations/`, standalone skills in `skills/` and evaluations in `benchmark/`.
