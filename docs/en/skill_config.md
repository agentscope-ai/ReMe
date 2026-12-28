# Skill configuration

Use a skill to share a procedure across background agents. For a single project rule, [edit the project task](./manage_agent.md#task). [Service settings](./runtime.md) control tool and file access.

## Who will use the skill?

- For an interactive assistant that can run terminal commands, [install `reme-cli`](./quick_start_agent.md#skill) in your project.
- ReMe’s background agents use [`reme-fs-mcp`](https://reme.agentscope.io/en/prompts/skills#skill/reme-fs-mcp) for file operations and [`reme-record`](https://reme.agentscope.io/en/prompts/skills#skill/reme-record) for summaries and sources. The following example adds a review procedure to the session agent, `auto_memory`.

## 1. Write the instructions

For local storage, use `.reme-review` in the launch directory as the workspace. Create the folder and use an editor to add `SKILL.md`. Check any existing file before editing it.

```bash
mkdir -p .reme-review/skills/custom/team-review
```

```markdown
---
name: team-review
description: Check decisions, owners and action items when summarizing a team review.
---

Keep the owner and confirmation date for each action item. Mark missing owners as unassigned.
```

[ReMe](../../reme/plugins/context_agent/components/catalog.py) checks that `name` matches the directory name `team-review` and that `description` is nonempty. Describe when to use the skill in the header and put the procedure below it. For other storage backends, save the file at the corresponding workspace path.

## 2. Assign it to the session agent

Save `review.yaml` in the launch directory. Keep the two built-ins because this list replaces the inherited list. Only `auto_memory` gains the new skill. Project and global agents keep their existing selections.

```yaml
extends: default
components:
  context_agent:
    auto-memory.auto_memory:
      settings:
        skills:
          - reme-fs-mcp
          - reme-record
          - custom/team-review
```

Choose the parent preset (`default`, `default_as` or `default_cc`) for your [model](./model_config.md). Stop the previous service and review [approved directories](./connector.md#start). This example captures only new Codex conversations. For Claude Code only, replace `watch_claude` with `watch_codex`.

```bash
reme start config=review.yaml workspace.root=.reme-review jobs.connector-harness.watch_claude.enabled=false
```

## 3. Check the result

In a new conversation say, “We agreed on two tests in review. Lin owns the retry test. Nobody has taken the restart test yet.” After the turn is processed, check recent summaries in another terminal.

```bash
reme list_context type=session limit=3
```

Check the summary or sibling notes for the assigned and unassigned tasks. To verify that the instructions were opened, look for this command in the agent’s tool trace if available. The background agent runs it within the batch. An ordinary CLI session lacks this extra access.

```text
cat remefs://skills/custom/team-review/SKILL.md
```

## When do changes take effect?

The [background agent](../../reme/plugins/context_agent/components/agent/base.py) sees the name, description and path first. It opens the full instructions when needed, so a selected skill may go unused on a given turn.

| Reference | Read-only path for the agent | Update |
| --- | --- | --- |
| `reme-record` | `remefs://skills/builtin/reme-record/SKILL.md` | The service reads the file for its configured language from the package |
| `custom/team-review` | `remefs://skills/custom/team-review/SKILL.md` | The next batch that uses the file checks its version |

- **Edited the instructions?** Wait for the next batch. The current batch and its retries keep their original version.
- **Added or removed a skill?** Reload the configuration after changing `skills`. An empty list clears all selections. Avoid duplicate names on one agent.
- **The agent knows the name but cannot open the file?** Check that `job_tools` includes `shell` and permits `cat`. Keep `read_inbox` when customizing the tool list. Reminder tools also need `refs.personal`.
