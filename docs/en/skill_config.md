# Skill configuration

A skill gives an assistant instructions for a task. For example, a team review skill can ask it to record an owner for every action item. [Permissions](./runtime.md) still control which files it can read or edit.

**For a single project rule**, such as recording who approved a retry change and whether restarts were tested, [edit that project’s task](./manage_agent.md#task). For a procedure shared by several agents, write one Skill so you only need to maintain one set of instructions.

## Who will use the skill?

| Skill | Purpose | Used by |
| --- | --- | --- |
| [`reme-cli`](https://reme.agentscope.io/en/prompts/skills#skill/reme-cli) | Choose terminal commands for files, indexes, management and system checks, with single-line and multiline input | External agents |
| [`reme-fs-mcp`](https://reme.agentscope.io/en/prompts/skills#skill/reme-fs-mcp) | Use granted file tools to inspect text and images, analyze data and edit notes | `auto_memory`, `auto-project`, `auto-dream`, `auto-finance` plugin |
| [`reme-record`](https://reme.agentscope.io/en/prompts/skills#skill/reme-record) | Consolidate summaries and topics, keep sources, and maintain tags and links | `auto_memory`, `auto-project`, `auto-dream`, `auto-finance` plugin |

To let your interactive Codex or Claude Code session use ReMe, [install reme-cli in your project](./quick_start_agent.md#skill). The example below customizes `auto_memory`, the assistant that updates session memory in the background.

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

[ReMe](../../reme/components/context_agent/catalog.py) checks that `name` matches the directory name `team-review` and that `description` is nonempty. Describe when to use the skill in the header and put the procedure below it. For other storage backends, save the file at the corresponding workspace path.

## 2. Assign it to the session agent

Save `review.yaml` in the launch directory. Keep the two built-ins because this list replaces the inherited list. Only `auto_memory` gains the new skill. Project and global agents keep their existing selections.

```yaml
extends: default
components:
  context_agent:
    auto_memory:
      skills: [reme-fs-mcp, reme-record, custom/team-review]
```

If you normally use `default_as` or `default_cc`, inherit that preset on the first line. [Configure the model](./model_config.md) and confirm the allowed [session directories](./configuration.md#roots) before stopping the previous service and starting this one.

```bash
reme start config=review.yaml workspace_dir=.reme-review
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

The [background agent](../../reme/components/context_agent/base.py) sees the name, description and path first. It opens the full instructions when needed, so a selected skill may go unused on a given turn.

| Reference | Read-only path for the agent | Update |
| --- | --- | --- |
| `reme-record` | `remefs://skills/builtin/reme-record/SKILL.md` | Restart after upgrading to load the localized file from the package |
| `custom/team-review` | `remefs://skills/custom/team-review/SKILL.md` | The next batch that uses the file checks its version |

- **Edited the instructions?** Wait for the next batch. The current batch and its retries keep their original version.
- **Added or removed a skill?** Reload the configuration after changing `skills`. An empty list clears all selections. Avoid duplicate names on one agent.
- **The agent knows the name but cannot open the file?** Check that `job_tools` includes `shell` and permits `cat`. Keep `read_inbox` when customizing the tool list. Reminder tools also need `personal_agent_id`.
