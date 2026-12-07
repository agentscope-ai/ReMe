# Auto Dream

Auto Dream consumes new Codex and Claude Code events directly and maintains Personal, Procedural and Wiki memory. Each Markdown file holds one subtopic with currently valid, useful information.

## Inputs and defaults

| Task | Input | Directory | Default |
| --- | --- | --- | --- |
| auto_dream_personal | The same Codex/CC Markdown dialogue as Auto Memory | digest/personal/ | On |
| auto_dream_wiki | The same Markdown dialogue | digest/wiki/ | On |
| auto_dream_procedural | JSONL execution traces, including tool arguments and results | digest/procedure/ | Off |

Paths follow `digest_dir`. A collector publishes one shared resource package with Markdown slices by original working directory, then delivers each slice independently to Auto Memory, Project Runtime, Personal and Wiki. Project Runtime applies its directory keywords before admission. Each task owns its inbox and progress.

Start with `reme start config=proactive`; `proactive_cc` and `proactive_as` use the same workflow. To enable Procedural, enable its Runtime and add `auto_dream_procedural` to the Codex/CC trace outputs' recipients. No trace events accumulate for it by default. See [Auto Resource](./auto_resource.md) for collection and routing.

## Count or time triggers

Each Dream independently uses:

```yaml
event_trigger:
  pending_turns_threshold: 20
  max_interval_hours: 6
```

A nonempty inbox runs when either pending complete QA turns **exceed 20** (21 or more), or **more than six hours** have passed since the last successful processing.

Collectors publish stable completed-turn identities. Progress messages, tools, images and resource files do not add QA turns. A turn spanning several collection batches is counted once. Scheduling uses inbox metadata rather than parsing source text to estimate counts.

Before the first success, time starts at the first input's admission, not its original event timestamp. Empty inboxes do not run. Failures do not advance the success time and use the existing retry backoff.

A trigger saves its selected input IDs in the task's `event_batch.json` before claiming or executing the model. Bounded claims respect item and byte limits; the selection is filtered against pending inputs after each receipt and on restart. Even a failed first attempt preserves its boundary. Inputs arriving during processing wait for the next trigger.

Configure thresholds through YAML or Studio task settings. `event_trigger: null` restores ordinary event processing. The policy cannot be combined with a separate event cooldown. Status includes `pending_turns`, `waiting_reason=waiting_batch` and `waiting_until`.

## Task requirements and Skill

Each task's requirements live in `TASK.md` under its Runtime directory. Built-in `initial_task` text in `reme/config/proactive.yaml` creates missing task files only; existing files remain user-controlled. To change requirements, get `task_path` from `manage_proactive_runtime(action="status", agent_name=...)` and edit that file with the workspace file tools. Each run reads the current file and embeds its contents with the claimed events in the query, so the Agent can use the requirements directly.

- Personal keeps explicitly provided or confirmed preferences, background, collaboration practices and long-term requirements, with their scope.
- Procedural keeps verified methods, prerequisites, steps, outcomes and failure boundaries.
- Wiki keeps grounded concepts, facts and conclusions with their context and applicability.

The shared `memory-dream` Skill reads new events, calls `list_digest_memory`, and uses Harness keyword/regex search and `search_workspace` to find related topics. Prefer updating an existing topic; create a distinct one only when needed.

Update in place, merge duplicates and remove invalid, superseded, redundant, no longer useful or explicitly forgotten content. Delete a topic file when no useful valid content remains. Old information that is still valid stays. Resolve conflicts using the original statement/effective time and scope.

Keep `name` equal to the filename stem and `description` to one accurate, plain sentence. Each topic is self-contained: include its facts, conditions, evidence summary and verification results. When useful, record source type, original time or session and turn identifiers as plain-text provenance. Temporary files under the configured `resource_dir` expire and must not be linked from long-term memory. Link related digest topics, including other categories. Repair affected links within the bound category after merges, deletions or renames; report affected references outside it.

## Shared Markdown checks

Both `memory-dream` and `proactive-record` call the private `check_markdown()` tool without arguments. The framework binds its profile and output scope.

- Digest checks frontmatter, name, description, nonempty body and local links throughout the bound category, rejects links to temporary resources whether they still exist or have expired, and lists this run's changes. Retrying cannot skip errors left by a failed run.
- Record checks reminder fields, priority, message and local links; a valid empty body is allowed.
- Topic deletion checks affected references; incoming links from other categories are warnings.

Fix reported errors and repeat until `valid=true`. The framework uses the same validator before acknowledging inputs, even if the Agent omitted the tool call. Invalid output fails the round and leaves inputs for retry. The checker validates structure and links; the Agent must verify facts and usefulness against the sources.

## Submit one concise reminder

After validation, call the tool when useful:

```text
submit_summary(messages="Saved the working agreement you confirmed as the project's long-term default.")
```

It accepts only `messages`, a string describing a decision or substantial change, and optional `priority`, defaulting to P2. Use P1 for a user decision and P0 only for an immediate need:

```text
submit_summary(priority="P1", messages="Should this project use Chinese or English by default?")
```

Routine organization, minor edits and no change stay silent. Omit the call or pass empty `messages`; neither creates an outbox entry. The tool submits reminders; the framework owns task completion and inbox acknowledgement. References include actual modified files and run provenance; notification IDs are not file paths. Outbox delivery is reliable, but submission does not mean the user has seen it.

Restart after changing built-in Skill templates to refresh their process cache.

## Durable references

Digest links, images and source metadata must not target the configured `resource_dir`. Dialogue, trace, screenshot and other input packages expire, even if their files currently exist. Keep essential evidence, conditions and verification results in the memory body, and cite durable workspace memory, daily records or original public URLs. Both `check_markdown` and final validation enforce this rule before acknowledging input.
