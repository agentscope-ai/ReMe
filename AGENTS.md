# ReMe

Workspace files are the source of truth. Indexes, graphs, snapshots and caches must be rebuildable.
Read the implementation and public schemas before changing behavior. Preserve unrelated working-tree edits.

## Follow the user action

```text
HTTP / MCP / CLI → configured Job → Steps → Components
```

| In `reme/` | Responsibility |
| --- | --- |
| `reme.py`, `services/` | Dispatch commands, serve HTTP and MCP, handle authentication, framing and CLI output. |
| `builtin/`, `config/` | Ship presets and skills. Parse arguments, environment, inheritance and overrides. |
| `jobs/` | Execute YAML workflows with `base`, `stream`, `background` or `cron`. |
| `steps/` | Validate request arguments, use capabilities or application state and fill the response. |
| `components/` | Own reusable resources, including outbound Clients. Keep each backend beside its contract. |
| `core/` | Assemble the application, resolve dependencies, manage lifecycle, history and Job visibility. |
| `daemon/` | Discover and supervise workers. Reserve restarts and hand off after the HTTP acknowledgement. |
| `plugin/` | Discover, validate and activate installed extensions. Keep command parsing in `services/cli/`. |
| `schema/`, `enumeration/`, `utils/` | Define shared data contracts, names and primitives. |

Find the Job in `builtin/config/`. Both `default.yaml` and `connector.yaml` extend `file_system.yaml`. Studio extends `default.yaml`. For example, `dashscope_search` selects
`web_search_step`, whose `search: default` resolves to `components.search.default`. Keep business rules
behind the Job. Register built-ins before `R.freeze()`. Plugins extend only their application's registry.

## Runtime rules

- The service owns the application lifespan. Embedded callers use `async with Application(**config)`.
  Select HTTP, MCP or a plugin host with `create_service(app)`.
  `reme start job=version` runs locally. `reme version` calls the running service. Keep plugin management local.
- Use `bind()` for component dependencies and `Ref` for Step dependencies. Build fresh Steps per call.
  Start dependencies first and close in reverse, including after failure. Publish replacements atomically.
- Apply `enabled`, `enable_serve` and `service.jobs` before registration. An empty list exposes nothing.
  Intersect nested scopes using raw Job names. MCP skips streams. Background stays internal. Cron is private unless explicitly enabled for serving.
- Use `StreamJob.stream()` for cancellation and a single DONE. HTTP handles SSE and heartbeats.
- Parse `remefs://` via `RemePath`. Intersect grants in file Steps and FileSystem, use Storage for I/O,
  and pass only authorized input to Rust. Preserve containment, limits, atomic writes and version checks.
  Each shell starts independently. Only explicitly authorized local tools can select machine paths.

## Delivery

Migrate callers, configuration, registration, tests and docs together. Remove obsolete paths. Keep secrets,
runtime state and build output out of commits. Use isolated workspaces and mock external providers.

- Use Python 3.11+ and the engine pinned in `pyproject.toml`. Run focused tests, then
  `python -m pytest tests/unit -q --tb=short` and `pre-commit run --all-files`.
- Check moved packages in an installed wheel outside the checkout. Verify resources, CLI, HTTP and MCP.
  Test plugins pinned to historical versions in separate environments.
- Follow the engine workflow for Rust. For Studio use Node 22.13+ and run format, type and test checks.
  Edit guides in `docs/` and run `npm test` and `npm run build` from `github-pages/`.
