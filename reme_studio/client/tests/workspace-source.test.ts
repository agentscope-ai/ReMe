import assert from "node:assert/strict";
import test from "node:test";
import type { ReMeClient } from "../src/reme-client.ts";
import { requestWorkspace } from "../src/workspace.ts";

test("search results open and save through the same logical filesystem", async () => {
  const calls: unknown[] = [];
  const path = "remefs://daily/%E7%AC%94%E8%AE%B0.md";
  const client = {
    async request(job: string, body: object) {
      calls.push([job, body]);
      return {
        success: true,
        metadata: {},
        answer: { content: "line", version: "db:7:2", truncated: true },
      };
    },
  } as unknown as ReMeClient;
  const signal = new AbortController().signal;
  const opened = await requestWorkspace(client, { type: "load", path }, signal);
  assert.equal(opened.answer, "line");
  assert.deepEqual(opened.metadata, { version: "db:7:2", truncated: true });
  await requestWorkspace(
    client,
    { type: "save", path, content: "new", expectedVersion: "db:7:2" },
    signal,
  );
  assert.deepEqual(calls, [
    ["read", { path }],
    [
      "write",
      { path, content: "new", mode: "replace", expected_version: "db:7:2" },
    ],
  ]);
});

test("Studio browses logical paths and uses one search Job for text and tags", async () => {
  const calls: unknown[] = [];
  const client = {
    async request(job: string, body: object) {
      calls.push([job, body]);
    },
  } as unknown as ReMeClient;
  const signal = new AbortController().signal;
  await requestWorkspace(client, { type: "list", path: "daily/a b" }, signal);
  await requestWorkspace(
    client,
    { type: "tagFiles", path: "", tags: ["work"], page: 2 },
    signal,
  );
  await requestWorkspace(
    client,
    { type: "search", path: "daily", tags: ["work"], query: "bird" },
    signal,
  );
  assert.deepEqual(calls, [
    ["list_workspace", { path: "remefs://daily/a%20b", include_hidden: false }],
    ["search", { path: "remefs://", tags: ["work"], page: 2, limit: 100 }],
    [
      "search",
      { path: "remefs://daily", tags: ["work"], query: "bird", limit: 50 },
    ],
  ]);
});
