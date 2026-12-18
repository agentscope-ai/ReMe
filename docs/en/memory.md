# Session, project and global memory

![Three memory scopes](../figure/reme5/scopes.svg)

Use the [mail incident](./blog/reme5.md) to decide where a fact belongs. These are examples. Actual wording depends on the model and task.

| Agent | Default location | Example |
| --- | --- | --- |
| auto_memory | `auto_memory/<harness>/<session_id>/` | Reproduction steps and the next test |
| project_context_agent | `project/<name>/` | Hold mailer retries until server deduplication is verified |
| dream_global | `dream_global/` | Stable preferences supported across multiple projects |

Each task consumes its own inbox. One emergency decision should stay local to its project. Read `OVERVIEW.md` for the current conclusion, sources and remaining work. As evidence accumulates, an agent can move detail to linked subpages.

## Correct an old conclusion

Record the new test result with its source. If the same ID produces a single delivery on Thursday, specify the version and conditions tested. Then [query context](./context.md) to see if the handoff has caught up.
