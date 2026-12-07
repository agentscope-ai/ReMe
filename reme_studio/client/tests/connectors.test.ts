import assert from "node:assert/strict";
import test from "node:test";
import {
  connectorPayload,
  projectInputUpdates,
  type ConnectorRequest,
  type ConnectorView,
} from "../src/connectors.ts";
import { requestWorkspace } from "../src/workspace.ts";
import type { ReMeClient } from "../src/reme-client.ts";

test("project input setup preserves other recipients and retries completed outputs", () => {
  const sources = ["codex", "claude_code"].map((name) => ({
    source_id: `preset:${name}_dialogue_cron`,
    outputs: [
      {
        source: `${name}_trace`,
        remote_client: null,
        runtime_names: ["trace_owner"],
      },
      {
        source: `${name}_dialogue`,
        remote_client: null,
        runtime_names: ["auto_memory"],
      },
    ],
  })) as ConnectorView[];
  const updates = projectInputUpdates(sources, "auto_project_reme");
  assert.equal(updates.length, 2);
  assert.deepEqual(updates[0], {
    type: "connector",
    action: "update",
    source_id: "preset:codex_dialogue_cron",
    outputs: { codex_dialogue: ["auto_memory", "auto_project_reme"] },
  });
  sources[0].outputs[1].runtime_names.push("auto_project_reme");
  assert.equal(projectInputUpdates(sources, "auto_project_reme").length, 1);
  assert.throws(() =>
    projectInputUpdates(sources.slice(0, 1), "auto_project_reme"),
  );
});

test("source updates preserve false and empty targets without sending omitted settings", () => {
  assert.deepEqual(
    connectorPayload({
      type: "connector",
      action: "update",
      source_id: "preset:screen_capture_cron",
      enabled: false,
    }),
    {
      action: "update",
      source_id: "preset:screen_capture_cron",
      enabled: false,
    },
  );
  assert.deepEqual(
    connectorPayload({
      type: "connector",
      action: "update",
      source_id: "preset:screen_capture_cron",
      name: " 项目动态 ",
      outputs: { screenshot: [] },
    }),
    {
      action: "update",
      source_id: "preset:screen_capture_cron",
      name: "项目动态",
      outputs: { screenshot: [] },
    },
  );
});

test("custom sources use the single SSE creation contract with unicode targets", async () => {
  const calls: [string, unknown][] = [];
  const client = {
    request: async (job: string, body: unknown) => {
      calls.push([job, body]);
      return { success: true, answer: {}, metadata: {} };
    },
  } as unknown as ReMeClient;
  await requestWorkspace(
    client,
    {
      type: "connector",
      action: "create",
      name: "项目动态",
      runtime_names: ["项目跟进", "notes"],
      binding: { url: "https://example.com/events" },
    },
    new AbortController().signal,
  );
  assert.deepEqual(calls, [
    [
      "manage_connector",
      {
        action: "create",
        name: "项目动态",
        runtime_names: ["项目跟进", "notes"],
        binding: { url: "https://example.com/events" },
      },
    ],
  ]);
});

test("the host rejects presentation data, retired actions and malformed source operations", async () => {
  const client = {
    request: () => assert.fail("invalid requests must not reach the backend"),
  } as unknown as ReMeClient;
  const base = {
    type: "connector",
    action: "update",
    source_id: "preset:screen_capture_cron",
  };
  for (const value of [
    base,
    { ...base, enabled: null },
    { ...base, enabled: "false" },
    { ...base, emoji: "📋", enabled: false },
    { ...base, action: "pause" },
    { ...base, connector_job: "other", enabled: false },
    { ...base, source_id: "../other", enabled: false },
    { ...base, name: " " },
    { ...base, runtime_names: [] },
    { ...base, outputs: {} },
    { ...base, outputs: { screenshot: null } },
    { ...base, outputs: { "../escape": [] } },
    { ...base, outputs: { screenshot: ["Notes", "notes"] } },
    { ...base, outputs: { screenshot: ["../task"] } },
    {
      type: "connector",
      action: "create",
      name: "source",
      runtime_names: [],
      binding: { url: "https://example.com" },
    },
    {
      type: "connector",
      action: "create",
      name: "source",
      runtime_names: ["notes"],
      binding: { url: "file:///private/events" },
    },
  ]) {
    await assert.rejects(
      requestWorkspace(
        client,
        value as ConnectorRequest,
        new AbortController().signal,
      ),
      { key: "invalidWorkspaceRequest" },
    );
  }
});
