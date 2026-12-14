# Development guide — `integrations/dsh`

Two things live here:

1. **A failure-mode checklist** to run _before_ implementation, so that omissions are found
   while writing the spec instead of during PR review.
2. **A defect → oracle mapping table.** Every defect that has already been found here is
   recorded with the executable check that now prevents it from recurring. A new defect is not
   closed until it has a row here, a regression test, and — if it is a non-obvious constraint —
   a line in `../AGENTS.md`.

See `../AGENTS.md` for the invariants these checks defend.

---

## 1. Failure-mode checklist (before implementation)

For every feature or bug fix, answer all eight categories **in the spec or the PR description**.
"Concurrency / interruption / timeout" are the ones that get skipped and are the ones that
produced the most defects.

| #   | Category                   | The question                                                                                                        | Acceptance                                                                             |
| --- | -------------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| 1   | **Concurrency**            | Can two requests, two clicks, or two tabs trigger this at the same time? What is the single winner?                 | one resource, or explicit last-writer semantics                                        |
| 2   | **Interruption**           | What if the user cancels, navigates away, closes the tab, or the plugin unloads mid-operation?                      | lock/cleanup released at the true end of the process, not at the request               |
| 3   | **Timeout**                | What happens on timeout, on a hung child, on a server that never answers?                                           | bounded, distinguishable error; no leaked process, no leftover state file              |
| 4   | **Identity switch**        | What if the user switches workspace / interpreter / endpoint while an async result is in flight?                    | the stale result is dropped, and the new subject's state is not polluted               |
| 5   | **Restart**                | What survives a restart, and what is re-derived?                                                                    | persisted state is the minimum needed and is re-validated on read                      |
| 6   | **Partial failure**        | What if the operation fails halfway — after some writes, after a spawn?                                             | no half-written state, no orphaned resource, error is honest about what did not happen |
| 7   | **Ambiguous input**        | What if the file has a duplicate key, a blank value, a trailing comment, CRLF, a value that looks empty but is not? | the merge rule is stated and matches the reader's rule                                 |
| 8   | **Platform / environment** | Windows vs POSIX path case, separators, code pages, proxy, real vs simulated?                                       | the simulated platform's own semantics are used, not the host's                        |

**Rule:** if a category has no answer, that is not a blocker — it must be _written down_ as an
accepted risk with an owner. Silent absence is what creates defects.

### 1.1 Behaviour contract (write this before the tests)

For each new behaviour, write three lines before writing any test.

```text
Pre-conditions:   what must hold before the call is meaningful
Post-conditions:  what must hold after the call returns
Undefined:        what happens when the input is out of range / concurrent /
                  interrupted — or an explicit "not guaranteed"
```

Then: **every post-condition gets at least one assertion.** A test that only checks that the
code ran is not a post-condition test.

Two rules that follow from this and are easy to get wrong:

- **Coverage is not a quality gate.** For LLM-written tests, actual defect-detection rates are
  often near zero because the _oracle_ fails to capture the faulty behaviour. Use coverage as a
  signal for untested paths, never as a merge gate.
- **The oracle must not be the implementation.** A test whose expected value comes from running
  the code under test proves the code agrees with itself. Derive the expected value from the
  contract, from an independent second implementation, or from a real system.

---

## 2. Defect → oracle mapping

Each row is a defect that already occurred here. The right-hand column is the executable check
that now stands in its place. **When you fix a defect in this table, keep the row and confirm
the check still fails without the fix.**

### A. Asynchronous state not bound to its subject

| Defect                                                                                                             | Oracle                                                                                           | Type      |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ | --------- |
| Workspace drafts (incl. a newly typed API key) survived a workspace switch and were submitted to the new workspace | type a key → switch workspace → save → assert the payload carries nothing from the old workspace | invariant |
| Install polling read the globally latest job, so another installation replaced the displayed progress              | poll and cancel by job id; assert the progress shown belongs to the started job                  | invariant |
| An install answer for a different interpreter was applied to the current one                                       | fence success and error answers by interpreter **and** request generation                        | invariant |
| A `record-changed` refusal silently re-aimed "forget" at a record the user never saw                               | the second confirmation must name the same endpoint and pid as the first                         | invariant |
| The LLM probe tested the on-disk `.env` while the form held unsaved edits                                          | assert the test button is disabled when any probe-dependent key differs from disk                | contract  |
| Only interpreter paths differing in case were found by the Host but dropped by the client                          | compare with the shared interpreter key helper, not `!==`                                        | contract  |

### B. Process and lifetime

| Defect                                                                                                                                                                                                                | Oracle                                                                                                                                                       | Type      |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------- |
| Ownership checked only "is the pid alive", so a service on 2444 looked managed and stop targeted the wrong pid                                                                                                        | managed ⟺ endpoint matches **and** pid alive **and** process image is still Python/reme                                                                      | invariant |
| The child had no `error` listener, so a missing executable raised an unhandled `ENOENT`                                                                                                                               | assert no unhandled exception and no state file after a failed spawn                                                                                         | invariant |
| Two concurrent starts both passed the health check and spawned separate processes                                                                                                                                     | two concurrent requests produce exactly one spawn                                                                                                            | invariant |
| The interpreter unlocked before the cancelled pip process actually exited                                                                                                                                             | assert the lock is held until process exit                                                                                                                   | invariant |
| A cancelled install was reported as finished 15 s after the force-kill, so a second installation started while the first child was still unconfirmed                                                                  | assert the job is still `running`/`cancelling` after every escalation timer has fired, and that a second `start()` for the same interpreter creates no child | invariant |
| Disposing the plugin sent only the graceful signal, so a POSIX child that ignored `SIGTERM` outlived the Host                                                                                                         | assert the force-kill follows on the dispose path, and that the dispose path settles no job itself                                                           | invariant |
| `expectPid` was optional on the wire                                                                                                                                                                                  | protocol-level: assert a record-changing refusal without a pid is rejected                                                                                   | contract  |
| A record left under a path prefix of the same origin (`…/reme`) was treated as a foreign process, so the tab could neither stop nor replace it — the port stayed occupied with no way out                             | a leftover record on the endpoint's origin is adopted (managed, with its pid) and a start replaces it                                                        | invariant |
| The adoption wrote the record it had read before a slow ownership probe, overwriting a launch that had meanwhile recorded its own pid                                                                                 | the adoption compares and writes without yielding in between: a record that changed during the probe keeps its pid and its endpoint                          | invariant |
| The leftover record could not be re-keyed because the state file was not writable, so the conflict branch had no way out                                                                                              | the conflict branch replaces a provably owned leftover even when the re-keying write fails                                                                   | invariant |
| A conflict held by a recorded process whose identity cannot be read left the tab with no action at all: no Stop (it is not ours to signal), no Start (a conflict disables it) and no Forget (nothing had refused yet) | the record travels with the status, so the card offers "Forget this record", and a start names it as an unverified record                                    | invariant |

### C. File and configuration semantics

| Defect                                                                                                                                                                                                                                                                                | Oracle                                                                                                                                                      | Type     |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| `.env` merge rewrote the first occurrence while parsing kept the last, so an old key stayed effective                                                                                                                                                                                 | a duplicated updated key must have every occurrence rewritten                                                                                               | contract |
| Clearing a non-secret field omitted the key, leaving the previous value on disk                                                                                                                                                                                                       | assert an explicit clear reaches the file; assert an untouched field is preserved                                                                           | contract |
| An emptied secret draft was written as an empty value, so the merged file failed the "key is required" validation and every other change was lost                                                                                                                                     | assert an emptied secret never reaches the payload and that the stored key survives the save                                                                | contract |
| A successful `.env` save cleared the whole draft, so an edit typed while the save was in flight reverted to the submitted value                                                                                                                                                       | submit one value, type another before the response, assert the field still shows the newer one and the payload carried the submitted one                    | contract |
| The managed `.env` keys, their secret flags and their update rules were written twice, once in the Host and once in the tab                                                                                                                                                           | assert both sides derive them from `environment/env-fields.ts`                                                                                              | contract |
| Validation ran on the submitted values, not on the merged file                                                                                                                                                                                                                        | a submission that is valid but merges into an invalid file must be rejected                                                                                 | contract |
| `authToken` was accepted and documented but never sent                                                                                                                                                                                                                                | assert `Authorization: Bearer` on the client request and on the Host probe, scoped to the configured endpoint                                               | contract |
| The backend could be cleared into an empty `LLM_BACKEND`, which names no backend, so the service refused to start while the probe tested `openai`                                                                                                                                     | assert the saved file holds the default backend, and that the probe reports an empty backend as incomplete                                                  | contract |
| The same held for `EMBEDDING_BACKEND`: ReMe 0.4.0.x declares `as_embedding` with `${EMBEDDING_BACKEND:-openai}` and instantiates it, so an empty value named no backend either                                                                                                        | assert the saved file holds `EMBEDDING_BACKEND=openai` after the selection is cleared                                                                       | contract |
| A known backend written in the wrong case was folded to the default, so the probe tested a configuration ReMe's case-sensitive registry refuses                                                                                                                                       | assert the probe reports the spelling to use and sends no request                                                                                           | contract |
| The protocol table was consulted with a plain lookup, so it inherited `Object.prototype`: `constructor` and `__proto__` were taken for known backends — the probe built a malformed snippet, and their upper-case spellings were reported as known backends written in the wrong case | assert such a name is probed tolerantly with the default protocol, that the snippet holds no `undefined`, and that it is never reported as a wrong spelling | contract |

### D. Protocol and identification

| Defect                                                                                                                                                             | Oracle                                                                                                               | Type      |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- | --------- |
| A generic HTTP server answering `200 {}` was accepted as a running ReMe                                                                                            | assert a response without the expected health fields is reported as not connected                                    | contract  |
| The Host's health probe repeated the request, authentication and timeout logic of the shared ReMe client, and accepted a health report without the expected fields | assert the probe answers through the shared client and that an unparsable health report is reported as not connected | contract  |
| The SRC gateway's method signature convention was not pinned                                                                                                       | assert every gateway method takes exactly one plain identifier parameter `input`                                     | contract  |
| The manager and gateway service keys collided, so every `/api/remeEnv/*` returned 404                                                                              | assert the distinct service keys and the shared wire namespace                                                       | contract  |
| The browser fetched the service URL itself                                                                                                                         | assert `globalThis.fetch` is never called by the tab                                                                 | invariant |

### E. Platform and paths

| Defect                                                                               | Oracle                                                               | Type     |
| ------------------------------------------------------------------------------------ | -------------------------------------------------------------------- | -------- |
| Windows fixtures were resolved with the host's `node:path`, failing 9 tests on macOS | a POSIX fixture resolves correctly on a Windows host, and vice versa | contract |

### F. Alignment with the external system

| Defect                                                                                                                                        | Oracle                                                                                | Type     |
| --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | -------- |
| The probe preferred `LLM_BASE_URL` for `gemini`/`ollama`/`xai`, whose credential classes never read it — a working config was reported broken | run the probe against a local mock server and assert the target host for each backend | contract |
| The Anthropic base was stripped of `/v1`, so the probe passed while the service 404'd                                                         | assert the probe builds the URL the way the provider SDK does, with no base rewriting | contract |
| The xAI probe was forced to require `LLM_BASE_URL`                                                                                            | assert an xAI config with only key and model probes successfully                      | contract |

### G. Coverage and hygiene

| Defect                                                                                                                                                   | Oracle                                                                                                                                              | Type      |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| The settings test's VM context lacked `setTimeout` and friends, so cleanup leaked                                                                        | the VM context provides the timer globals; no `ReferenceError` or React cleanup warning in the output                                               | invariant |
| The settings card read the form model directly and needed a manual publish tick, so a model-driven repaint could be missed                               | assert the card repaints when the model publishes, without a publish tick of its own, and that the save button follows the model's own saving state | contract  |
| A guard regex covered one spelling of a base rewrite only                                                                                                | assert the behaviour, not the spelling                                                                                                              | contract  |
| A code span holding an example endpoint was rendered as a clickable link by the Web GUI, which links a code span whose content is exactly an http(s) URL | assert the user docs hold no code span the GUI turns into a link                                                                                    | contract  |

### H. Harness contracts (the layer between the framework and the machine)

`src/environment/host/` is harness code: it sits between DSH and the user's machine and carries
the risk. Harness code is empirically the least-tested part of an agentic system — a study of
real agentic systems found 122 harness bugs, 88 of them previously unknown and 69 confirmed by
their developers (see [Sources](#3-sources)). Test the **contract**, not the return value.

| Contract                                                                                  | Oracle                                                                                                           |
| ----------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| A gateway result must be JSON-safe — no `undefined` property                              | build a return that necessarily contains `undefined`; assert the key is **gone** after serialization, not `null` |
| A failed spawn leaves no state behind                                                     | assert both the distinguishable error code and the absence of any state file                                     |
| Any write is atomic                                                                       | assert no half-written state exists after an injected failure                                                    |
| A child process that fails cannot raise an unhandled exception                            | assert no unhandled rejection escapes the process                                                                |
| A cancelled job holds its lock until the process exits                                    | assert the lock is still held at the moment of cancellation                                                      |
| A record-changing operation refuses when the record moved                                 | assert the refusal and that the record is still present                                                          |
| An interpreter's readiness was decided twice, so the tab offered a start the Host refused | assert the tab's **Start service** gate and the Host's start gate read the same predicate                        |

---

## 3. Sources

The rules above are not folklore. Each one exists because a measured study found the failure
mode it guards against. The numbers quoted here are from the papers' own abstracts.

- **Spec-driven test generation** — an agent that states pre-conditions, post-conditions and
  undefined behaviour before writing tests raised defect detection on production bugs by 9.8
  points. [arXiv:2608.17177](https://arxiv.org/abs/2608.17177)
- **Coverage and mutation score are weak gates for LLM-written tests** — fault detection rates
  are often near zero because the oracle misses the faulty behaviour, and mutation testing only
  marginally beats coverage. [arXiv:2609.09315](https://arxiv.org/abs/2609.09315),
  [arXiv:2607.22880](https://arxiv.org/abs/2607.22880)
- **A single-reference oracle inflates the measured value of test iteration** by roughly 9.5–14.9
  points, so an oracle derived from the implementation under test proves nothing.
  [arXiv:2608.19626](https://arxiv.org/abs/2608.19626)
- **Agent harness code is under-tested** — a study of real agentic systems found 122 harness
  bugs, 88 previously unknown and 69 confirmed by their developers.
  [arXiv:2610.04921](https://arxiv.org/abs/2610.04921)
- **Accumulating accepted review findings as behavioural rules** — a deployment that grew its
  rule set this way measured a 0% recurrence rate for the ruled-against error classes.
  [arXiv:2607.13091](https://arxiv.org/abs/2607.13091)
- **Context contamination across retries** — a failed attempt left in the context raises the
  per-step error rate by a cascade factor of about 7×, which is why a review round starts from a
  clean context. [arXiv:2605.08563](https://arxiv.org/abs/2605.08563),
  [arXiv:2603.21454](https://arxiv.org/abs/2603.21454)
- **Agent runs are not reproducible** — the same agent on identical inputs produces 2.3–4.2
  distinct action sequences per 10 runs, and a single-run evaluation misranks results about 29%
  of the time. [arXiv:2602.11619](https://arxiv.org/abs/2602.11619)
- **Iterative bug-fixing loops on clean code** — models claim to find bugs in entirely bug-free
  programs, and the process reaches a pseudo-fix cycle where the same edits are added and
  removed repeatedly. [arXiv:2609.10123](https://arxiv.org/abs/2609.10123)
- **Unverified review findings mislead the agent that has to fix them**, so a finding without
  evidence is a question, not a defect. [arXiv:2610.36010](https://arxiv.org/abs/2610.36010)
