# AGENTS.md — `integrations/dsh`

Guidance for coding agents working on the DSH plugin (`@agentscope-ai/reme-dsh-plugin`).
The repository-root `AGENTS.md` covers the Python side of ReMe (`reme/`, jobs, steps, workspace).
This file covers only the TypeScript plugin. It deliberately contains **no** architecture
overview, no file tree, and no restatement of linter or formatter rules — every line below
records a constraint that cannot be inferred from the source tree, each one learned from a
defect that actually shipped once.

Read `docs/environment.md` (EN) / `docs/environment_ZH.md` (ZH) for user-facing behavior.
Read `notes/development.md` before implementing anything in this directory.

## Commands

```bash
npm run typecheck      # tsc --noEmit
npm run lint           # eslint
npm test               # node --test tests/*.test.mjs  (pretest runs the build)
npm run test:package   # six-version DSH matrix: packed import + source build + full suite
```

`npm run format:check` reports false failures on a Windows checkout with `core.autocrlf=true`:
there is no Prettier config here, so the default `endOfLine: "lf"` applies, while Git's checkout
leaves those working copies at `i/lf w/crlf` (confirm one with `git ls-files --eol <path>`). Run it
on a `core.autocrlf=false` export instead. The false failure only covers files whose working copy
is CRLF — a file you just added is LF, so a `format:check` complaint that names a **new** file is
real. Do not run `npm run format` across the whole directory — it rewrites unrelated files.

`npm run test:package` is the slow gate. Run it when the change touches the gateway
signature, `package.json` peer ranges, `cordis.patch.yml`, or anything under `src/environment/`.

## Local installation

> **Never point an install at the source directory. Build, pack, install the tarball.**

```bash
npm run build    # publishable build: dist/index.js + dist/client.js
npm pack         # -> agentscope-ai-reme-dsh-plugin-<version>.tgz
```

Then install that `.tgz`: `plugin_manager`'s `install_bundle` with `target` at the tarball, or
`dsh plugin --profile <name> add <path-to-tgz>`. `npm pack` runs `prepare`, so a separate
`npm run build` is needed only when you want to inspect the output before packing.

### Why

Pointing `target` at this directory leaves a **symlink into the repository** in the profile,
which trips three things at once:

| Trap                                                                           | Consequence                                                                   |
| ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| One careless edit in the repository changes the running plugin **immediately** | You cannot tell which copy is the release; live behaviour is not reproducible |
| Build and packing tools leave `node_modules/` and a lockfile in the repository | **dirties git**; source and install artifacts end up in one directory         |
| The directory is moved, deleted, or switched to another branch                 | The running plugin breaks                                                     |

`dist/` and `node_modules/` are in `.gitignore` — they are artifacts, not source. A tarball is
**not** ignored, so packing into this directory dirties git: pass
`npm pack --pack-destination <dir outside the repository>`, or keep `*.tgz` out of the tree.

### After changing the source

```bash
npm run build
npm pack --pack-destination <dir outside the repository>
plugin_manager remove_bundle   @agentscope-ai/reme-dsh-plugin
plugin_manager install_bundle  <path-to-tgz>
```

Then **reload the DSH page**. The **Host half does not hot-reload**: a change that runs in the
Host — anything under `src/` outside `src/client/` — needs a DSH restart, while a
`dist/client.js`-only change needs only a reload.

Unlike the rule lists below, this section is an operating discipline for local development
rather than a product defect, so it carries no review finding and no test.

## Traps

- **Never name a directory `env/`.** The repository root `.gitignore` line 15 is `env/`, which
  ignores a directory of that name at _any_ depth. Host-side code lives in `src/environment/`
  for this reason. Renaming it to `env/` silently removes it from git.
- **`registry` vs `cordis.patch.yml`.** The plugin registers a _manager_ service and a _gateway_
  service. `TypertRemoteService` self-registers under the key passed to its constructor, and
  the wire namespace is separate. The manager already owns `remeEnv`, so the gateway's service
  key **must** stay `remeEnvGateway` while the wire namespace stays `remeEnv`. Equal names make
  the gateway fail to activate and every `/api/remeEnv/*` call 404.
- **SRC gateway method signature.** DSH parses the method signature from `Function.toString()`.
  A gateway method must take **exactly one plain identifier parameter** named `input` — no
  default value, no destructuring, no rest parameter. The client calls it as
  `rpc.call("/api", "remeEnv/<method>", { args: { input: {...} } }, signal)`, and a no-argument
  method as `{ args: {} }`.
- **Gateway results must be JSON-safe.** An object may not contain an `undefined` property;
  omit the key instead. `undefined` does not survive the RPC boundary.

## Invariants

These are the ones that were broken before. They are not style preferences.

- **Every asynchronous result carries the identity of its subject.** A value that belongs to a
  workspace, a job, an interpreter, an endpoint, or a saved configuration must not be rendered,
  saved, or cancelled without that identity attached.
  - install state → `{ pythonPath, jobId, generation }`
  - workspace drafts and in-flight saves → the workspace path they belong to
  - service record → `{ endpoint, pid }`, pinned by pid
  - LLM probe → the **saved** `.env` on disk, not the form
  - a probe or check result → the interpreter it was computed for
    Use the shared key helpers (`environment/interpreter-key.ts`, `environment/endpoint-key.ts`)
    for comparison. Never compare interpreter paths with `!==`; the Host matches
    case-insensitively on Windows, so a path differing only in case is found by the Host and
    dropped by the client.
- **"Local" always means the DSH Host machine.** Python discovery, filesystem work, the LLM
  probe, and the service health check run in the Host. The browser must not fetch the service
  URL itself — the browser and the Host may be different machines. There is a test that
  replaces `globalThis.fetch` with a throwing stub to keep this honest.
- **Never act on a process you cannot identify.** Before offering or executing `stop`, confirm
  the recorded endpoint matches _and_ the pid is alive _and_ its process image is still a
  Python or `reme` executable. This is the protection against pid reuse. Refuse and keep the
  record otherwise.
- **A record the Host cannot verify travels with the status.** An unreadable identity is no
  proof, so the process is never signalled — but that record is the only way out of a port
  the plugin cannot clear, and the conflict card disables **Start**, so waiting for a refusal
  that names the record would leave the user with no action at all. The status carries the
  record, and the card offers **Forget this record**. (Review finding: PR690 round 5.)
- **A record filed under another path of the same origin is the same service.** The launch
  configures only host and port, so a leftover record (for example `…/reme`) describes the
  service the endpoint on screen talks to. It is re-keyed to the endpoint on screen and then
  managed like any other launch — **Stop** is offered and **Start** replaces it. Treating it
  as a foreign process leaves the user with a live process and no action at all. (Review
  finding: PR690 round 4, third-party review of the migration path.)
- **An example endpoint in the docs is written without its scheme.** The Web GUI turns a code
  span whose content is exactly an http(s) URL into a clickable link inside the code chip, so
  `http://127.0.0.1:2333/reme` is a link and `127.0.0.1:2333/reme` is not. A standard
  CommonMark renderer leaves a code span inert, so this only shows up in the GUI. (Review
  finding: PR690 round 4, second self-review.)
- **A child process that fails to spawn must not leave state behind.** Record the launch only
  after the spawn acknowledgement; attach an `error` listener so a missing executable does not
  become an unhandled `ENOENT`.
- **Serialize anything that creates a resource.** Two concurrent `start` requests must produce
  at most one child process. Re-check the phase inside the lock, not before it.
- **Keep a cancelled install locked until the process has actually exited.** The interpreter
  stays locked until the pip process is gone, then releases. **Only an observed exit may
  settle a job** — no timer may report one as finished. A job that claims to be done while
  its child is still alive lets a second installation start on the same interpreter, and
  two pips then write into one environment.
- **Termination is one path.** Cancelling an installation and disposing the plugin share
  it: a graceful signal first, then a force-kill. A child that ignored the graceful signal
  must not outlive the Host, so the dispose path does not wait for a grace period.
- **Only edited fields are written.** An empty non-secret value is an explicit clear; an
  untouched field keeps its stored value. A blank secret keeps the stored secret —
  **including when a replacement was typed first and then cleared**, because a credential
  cannot be deleted by emptying its control. The one exception is a key that names a
  default (`defaultValue` in `environment/env-fields.ts`): an empty selection there means
  "use the default", and the default is written out — ReMe applies a default only when the
  variable is **absent**, so an empty value would name no backend at all. (Review finding:
  PR690 round 5.)
- **A save drops only what it submitted.** When a save resolves, it removes the edits it
  carried and keeps every newer one. Clearing the whole draft throws away what the user
  typed while the request was in flight.
- **The managed `.env` keys have one definition.** The keys, their secret flags and their
  update rules live in `environment/env-fields.ts`; the Host and the tab derive theirs
  from it. Two lists drift, and the drift stays invisible until a secret is cleared by
  accident.
- **`.env` merge rewrites every occurrence of an updated key.** Parsing keeps the _last_
  occurrence, so rewriting only the first leaves an older value in force. Validate the **merged
  file**, not the submitted values. Preserve comments, unknown keys, ordering, and the file's
  own line endings.
- **A 200 response is not a healthy ReMe.** Validate the expected health-report fields before
  reporting the service as running; a generic HTTP server answering `200 {}` is "not connected".
- **The Host's health probe goes through the shared ReMe client.** The request, the
  authentication, the timeout and the health parser are the ones the rest of the plugin
  already uses. A second implementation of them drifts, and it drifted into accepting
  `health: {}` as a ReMe service.
- **One predicate decides what an interpreter can host.** `environment/dependency.ts` owns it;
  the tab's **Start service** button and the Host's start gate read the same one. The tab
  must never offer a start the Host refuses, and the Host must never refuse one the tab
  offers.
- **Bind the form model once.** `model.bind(project)` registers a publisher on the model,
  so a second `bind()` publishes every change twice. The card reads the model through the
  bound store and `useSyncExternalStore`: the model decides when the card repaints, not a
  manual tick next to it.
- **The LLM probe must mirror ReMe's own credential semantics.** The address for each backend
  must be the one that backend's credential class actually uses — `openai`/`dashscope`/
  `deepseek`/`moonshot`/`anthropic` read `LLM_BASE_URL`; `gemini`, `ollama`, and `xai` carry
  their own endpoint and ignore it. Build the URL exactly the way the provider's SDK builds it;
  never rewrite the base URL. The probe reads the **saved** `.env` on disk, so the test button
  must be gated on _any_ unsaved change to a probe-dependent key, not just the backend. The
  backend _name_ must be interpreted as ReMe interprets it: an empty value or a known name in the
  wrong case names a backend the service will refuse, so the probe reports that instead of
  testing a configuration the service cannot use. (Review finding: PR690 round 5.)
- **A lookup table is consulted by its own entries only.** A plain object literal
  inherits from `Object.prototype`, so `table[name]` answers for `constructor` and
  `__proto__` as well. A name that only hits an inherited member is **not** a known
  backend: it must be probed tolerantly like any other unknown name, and it must
  never be reported as a known backend written in the wrong case. Use
  `Object.hasOwn`. (Review finding: PR690 round 5, third-party review of `e9e572cd`.)
- **Credentials live only in the workspace `.env`.** Never write a secret into the DSH profile
  patch, never log one, and never read one back to the client in plaintext.

## Platform semantics

- **Paths carry their own flavor.** `host/paths.ts` selects `win32` or `posix` from the value
  itself. Never apply the host's `node:path` to a path that belongs to a simulated platform —
  that is what broke the Windows fixtures on macOS.
- **`reg.exe` output is GBK.** `parseRegQuery` matches the ASCII `REG_SZ` structure rather than
  decoding the bytes.
- **Python children need `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8`.**
- **Health is a direct Node `fetch` to `/health_check`.** Do not use `reme find_reme` — the
  system proxy makes it report a healthy local service as unreachable. `NO_PROXY` must be
  injected for `127.0.0.1`.

## Definition of done

A change in this directory is done when all of the following are true:

1. `npm run typecheck`, `npm run lint`, and `npm test` pass.
2. `npm run test:package` passes if the change touches the gateway signature, peer ranges,
   `cordis.patch.yml`, or `src/environment/`.
3. Every new asynchronous operation states, in the PR description, **what identity its result
   is bound to** — see the Invariants section.
4. Every failure mode that the change introduces has a case in
   `notes/development.md`, and that case is either covered by a test or explicitly marked as
   accepted.
5. A new rule added to this file carries the review finding it came from, and is referenced by
   at least one test. A rule that no test depends on is a rule nobody checks.

Rules are added here **only** from review findings that were accepted. Rules accumulate: a
deployment that grew its rule set from real review feedback this way measured a 0% recurrence
rate for the error classes the rules targeted. A rule that no longer prevents anything is
deleted, not kept.
