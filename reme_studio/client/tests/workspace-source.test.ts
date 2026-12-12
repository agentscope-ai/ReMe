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
    ["reme_read", { path }],
    [
      "reme_write",
      { path, content: "new", mode: "replace", expected_version: "db:7:2" },
    ],
  ]);
});
