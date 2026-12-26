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

Find the Job in `builtin/config/`. Both `default.yaml` and `connector.yaml` extend `file_system.yaml`.
Only supervised workers load `_managed.yaml`. Its Jobs follow the usual visibility rules. For example, `shell` selects
`fs_shell_step`, whose `file_system: default` resolves to `components.file_system.default`. Keep business rules
behind the Job. Register built-ins before `R.freeze()`. Plugins extend only their application's registry.

## Runtime rules

- The service owns the application lifespan. Embedded callers use `async with Application(**config)`.
  Select HTTP, MCP or a plugin host with `create_service(app)`.
  `reme start job=version` runs locally. `reme version` calls the running service. Keep plugin management local.
- Use `bind()` for component dependencies and `Ref` for Step dependencies. Build fresh Steps per call.
  Start dependencies first and close in reverse, including after failure. Publish replacements atomically.
- `enabled` controls execution. `expose` allows external calls through supported interfaces, including the local CLI.
  `service.jobs=[]` exposes nothing. Intersect nested scopes using raw Job names. MCP skips streams.
  Background stays internal. Cron defaults to internal.
- Use `StreamJob.stream()` for cancellation and a single DONE. HTTP handles SSE and heartbeats.
- Parse `remefs://` via `RemePath`. Intersect grants in file Steps and FileSystem, use Storage for I/O,
  and pass only authorized input to Rust. Preserve containment, limits, atomic writes and version checks.
  Each shell starts independently. Only explicitly authorized local tools can select machine paths.

## Delivery

The ReMe 0.5 release defines the public contract. Implement only the current design.
Do not add compatibility aliases, fallback paths or migrations for versions before 0.5.

Migrate callers, configuration, registration, tests and docs together. Remove obsolete paths. Keep secrets,
runtime state and build output out of commits. Use isolated workspaces and mock external providers.

- Use Python 3.11+ and `python -m pip install -e ".[core,dev]"`. Reuse the environment while dependencies match.
- Run focused tests as you work and parallelize independent checks.
  Before delivery, run `pre-commit run --all-files` and the full suite once with
  `python -m pytest tests/unit tests/integration tests/docker -q --tb=short --durations=20`.
- For built images, run `python tests/docker/smoke_image.py --image reme:smoke`.
- Check moved packages in an installed wheel outside the checkout. Verify resources, CLI, HTTP and MCP.
  Test plugins pinned to historical versions in separate environments.
- Use the published engine pinned in `pyproject.toml`. Build Rust only in the engine workflow.
  Edit guides in `docs/` and run `npm test` and `npm run build` from `github-pages/`.
