import assert from "node:assert/strict";
import test from "node:test";
import { requestWorkspace } from "../src/workspace.ts";
import type { ReMeClient } from "../src/reme-client.ts";
import type { WorkspaceRequest } from "../src/protocol.ts";
import {
  changedTaskSettings,
  taskPayload,
  type TaskRequest,
  type ProactiveRuntimeSettings,
} from "../src/tasks.ts";

const settings: ProactiveRuntimeSettings = {
  enabled: false,
  schedule: "0 8 * * *",
  min_trigger_interval_seconds: 0,
  event_trigger: null,
  notify_windows: [],
};

test("project creation binds project skills and preserves directory keywords", () => {
  const payload = taskPayload({
    type: "task",
    action: "create",
    agent_name: "auto_project_reme",
    agent_type: "event",
    project_name: "reme",
    task_description: "Maintain project memory.",
    settings: {
      ...settings,
      schedule: null,
      path_keywords: ["workspace/ReMe"],
    },
  }) as Record<string, unknown>;
  assert.equal(payload.project_name, "reme");
  assert.deepEqual(payload.path_keywords, ["workspace/ReMe"]);
  assert.deepEqual(payload.skills, ["project-memory", "manage-notebook"]);
  assert.deepEqual(
    taskPayload({
      type: "task",
      action: "update",
      agent_name: "auto_project_reme",
      settings: { path_keywords: [] },
    }),
    {
      action: "update",
      agent_name: "auto_project_reme",
      path_keywords: [],
    },
  );
  assert.throws(() =>
    taskPayload({
      type: "task",
      action: "create",
      agent_name: "unsafe",
      agent_type: "event",
      project_name: "../outside",
      task_description: "x",
      settings: { ...settings, schedule: null },
    }),
  );
});

test("task settings and task files use the management and workspace jobs", async () => {
  const calls: unknown[] = [];
  const path = "reme_agents/tmp/TASK.md";
  const client = {
    request: async (job: string, body: object) => {
      calls.push({ job, body });
      return { success: true, answer: {}, metadata: {} };
    },
  } as unknown as ReMeClient;
  for (const request of [
    {
      type: "task",
      action: "create",
      agent_type: "time",
      agent_name: "tmp",
      task_description: "原样\n",
      settings,
    },
    {
      type: "task",
      action: "update",
      agent_name: "tmp",
      settings: { enabled: false, notify_windows: [] },
    },
    { type: "load", path },
    {
      type: "save",
      path,
      content: "New\n",
      expectedMtime: "revision",
    },
  ] satisfies WorkspaceRequest[])
    await requestWorkspace(client, request, new AbortController().signal);
  assert.deepEqual(calls, [
    {
      job: "manage_proactive_runtime",
      body: {
        action: "create",
        agent_type: "time",
        agent_name: "tmp",
        ...settings,
        task_description: "原样\n",
      },
    },
    {
      job: "manage_proactive_runtime",
      body: {
        action: "update",
        agent_name: "tmp",
        enabled: false,
        notify_windows: [],
      },
    },
    { job: "load_file", body: { path } },
    {
      job: "save_file",
      body: {
        path,
        content: "New\n",
        expected_mtime: "revision",
      },
    },
  ]);
});

test("task IPC rejects unrelated identities, unsafe writes and retired operations", () => {
  for (const request of [
    { action: "update", agent_name: "Remy", settings: { enabled: true } },
    { action: "update", agent_name: "REMY", settings: { enabled: true } },
    { action: "update", agent_name: "../task", settings: { enabled: true } },
    { action: "save", agent_name: "task", content: "Text" },
    {
      action: "save",
      agent_name: "task",
      content: " ",
      expected_mtime: "revision",
    },
    { action: "update", agent_name: "task", settings: {} },
    { action: "update", agent_name: "task", settings: { agent_name: "other" } },
    { action: "query", agent_name: "task" },
    { action: "status", agent_name: "task" },
    { action: "delete", agent_name: "task" },
    { action: "read", agent_name: "task", path: "daily/other.md" },
  ])
    assert.throws(() =>
      taskPayload({ type: "task", ...request } as TaskRequest),
    );
});

test("interval creation and one-time rescheduling reach the management job", () => {
  const create = {
    type: "task",
    action: "create",
    agent_name: "follow_up",
    agent_type: "interval",
    task_description: "Remind me.",
    settings: {
      ...settings,
      schedule: null,
      first_delay_minutes: 30,
      interval_minutes: null,
    },
  } satisfies TaskRequest;
  assert.deepEqual(taskPayload(create), {
    action: "create",
    agent_name: create.agent_name,
    agent_type: create.agent_type,
    task_description: create.task_description,
    ...create.settings,
  });
  assert.deepEqual(
    taskPayload({
      type: "task",
      action: "update",
      agent_name: create.agent_name,
      settings: { next_delay_minutes: 0 },
    }),
    { action: "update", agent_name: create.agent_name, next_delay_minutes: 0 },
  );
  assert.throws(() => taskPayload({ ...create, agent_type: "event" }));
});

test("settings edits only patch changed fields, preserving concurrent pause and notification changes", () => {
  assert.deepEqual(
    changedTaskSettings(settings, { ...settings, schedule: "0 9 * * *" }),
    { schedule: "0 9 * * *" },
  );
  assert.deepEqual(
    changedTaskSettings(
      {
        ...settings,
        notify_windows: [
          { start: "09:00", end: "12:00" },
          { start: "14:00", end: "23:00" },
        ],
      },
      settings,
    ),
    { notify_windows: [] },
  );
  assert.deepEqual(changedTaskSettings(settings, { ...settings }), {});
});
