# Auto Dream

Auto Dream consumes new Codex and Claude Code events directly and maintains Personal, Procedural and Wiki memory. Each Markdown file holds one subtopic with currently valid, useful information.

## Inputs and defaults

| Task | Input | Directory | Default |
| --- | --- | --- | --- |
| auto_dream_personal | The same Codex/CC Markdown dialogue as Auto Memory | digest/personal/ | On |
| auto_dream_wiki | The same Markdown dialogue | digest/wiki/ | On |
| auto_dream_procedural | JSONL execution traces, including tool arguments and results | digest/procedure/ | Off |

Paths follow `digest_dir`. A collector publishes Markdown slices by original cwd and delivers them independently to Auto Memory, Notebook Follow-up, Personal, Wiki and Auto Project. Each task owns its inbox and progress.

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

The shared `memory-dream` Skill reads new events, calls `list_memory`, and uses Harness keyword/regex search and `search_workspace` to find related topics. Prefer updating an existing topic; create a distinct one only when needed.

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

## Auto Project

`auto_project` is one event Runtime using the shared `memory-dream` Skill and `list_memory`, `search_workspace`, `check_markdown` and `submit_summary` tools. Its `memory_scope` is `project`; the three Dream scopes are `personal`, `procedure` and `wiki`. The framework binds each session's target directory. `list_memory` takes no model-supplied arguments. Auto Project does not bind Notebook tools.

`components.agent_runtime.auto_project.projects` defaults to `{}`, so no project sessions start until source directories are configured. Initial YAML can provide:

```yaml
components:
  agent_runtime:
    auto_project:
      projects:
        reme:
          - /Users/me/work/ReMe
          - /home/me/work/ReMe
        mobile:
          - /Users/me/work/ReMe/reme_studio/mobile
```

The running mapping lives in `reme_agents/auto_project/config.json` and survives restart. Remy's `manage-projects`
Skill creates or reuses a project memory Runtime, manages source paths, and connects conversations collected from
Harness tools such as Codex and Claude Code. The Runtime maintains each project's long-term memory. Adding a project
normally reuses `auto_project`; create another Runtime when separate execution settings are needed.
With the service running, another terminal can manage mappings with:

```bash
reme manage_projects action=list
reme manage_projects action=upsert project_name=reme 'paths=["/Users/me/work/ReMe","C:/work/ReMe"]'
reme manage_projects action=delete project_name=reme
```

Project names use the same portable folder-name validation as Notebook, including Chinese names. Source roots must be absolute POSIX, Windows drive or UNC paths and need not exist on the server. Matching uses `event.metadata.working_directory`, includes descendants, and respects directory boundaries: `ReMe` does not match `ReMe2`. The deepest matching root wins. A normalized root cannot belong to two projects. Every source follows the same rule; missing, invalid or unrelated cwd and empty path lists match nothing.

A trigger freezes project assignments, then runs fresh sessions sequentially and commits each project's inputs separately. Ordinary project errors retain that project's inputs while other projects continue, then fail the overall Job for retry. Each attempt also admits new pending inputs, so a repeatedly failing project does not block other projects' new events. Cancellation or the overall timeout still stops execution. Successful inputs do not rerun after another project fails. Restart and mapping edits preserve frozen assignments. Changes affect inputs not yet frozen and do not replay history. Removing a mapping retains project files.

Memory lives under `{project_dir}/{name}/`, with `project_dir=project` by default. Code creates a missing empty `PROJECT.md` without overwriting existing content. The task's `initial_task` explains its role as the project introduction and topic entry point and how to develop it gradually from supported evidence. It may be empty or ordinary Markdown. Topic files retain the name/description frontmatter contract. Project Markdown is indexed, and retrieval is scoped before ranking. Links, images, HTML and source metadata must not reference expiring resources; final validation runs again before input acknowledgement.
