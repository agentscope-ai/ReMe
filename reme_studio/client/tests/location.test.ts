import assert from "node:assert/strict";
import { setTimeout as sleep } from "node:timers/promises";
import { test } from "node:test";
import { LocationReporter, type LocationState } from "../src/location.ts";
import { ReMeClient } from "../src/reme-client.ts";
import { SettingsProfile } from "../src/settings-profile.ts";
import { MemorySettings } from "./storage-fixture.ts";

async function waitFor(predicate: () => boolean) {
  for (let attempt = 0; attempt < 100 && !predicate(); attempt++)
    await sleep(5);
  assert.ok(predicate(), "Timed out waiting for reporter state");
  await sleep(0);
}

test("query mode retries the same fix from the shared settings document", async () => {
  const disk = new MemorySettings();
  const connection = { endpoint: "http://localhost:2333", mode: "custom" };
  disk.text = JSON.stringify({
    theme: "dark",
    connections: [connection],
    futurePreference: true,
  });
  const settings = new SettingsProfile(disk);
  await settings.load();
  let state: LocationState | undefined;
  let samples = 0;
  let online = false;
  let reject = false;
  const uploads: { id: string; captured_at: string }[] = [];
  const client = new ReMeClient("http://localhost:2333", async (url, init) => {
    assert.equal(url, "http://localhost:2333/location_append");
    const { expected_workspace, ...record } = JSON.parse(String(init?.body));
    assert.equal(expected_workspace, "/workspace");
    uploads.push(record);
    if (reject)
      return Response.json({
        success: false,
        answer: "The location ID already exists with different data",
        metadata: { code: "location_conflict" },
      });
    return online
      ? Response.json({ success: true, answer: {} })
      : Response.json({
          success: false,
          answer: "ReMe workspace changed.",
          metadata: { code: "workspace_changed" },
        });
  });
  const reporter = new LocationReporter(
    {
      platform: "web",
      async sample() {
        samples++;
        return {
          longitude: 20.5,
          latitude: 10.25,
          accuracy_m: 120,
          captured_at: new Date().toISOString(),
        };
      },
    },
    settings,
    (current) => {
      state = current;
    },
  );
  try {
    reporter.connect("one", client, "/workspace");
    await waitFor(() => state?.mode === "off");
    assert.equal(samples, 0);
    await reporter.configure("one", { mode: "query", intervalMinutes: 60 });
    assert.equal(uploads.length, 0);
    reporter.query();
    await waitFor(() => state?.status === "retrying");
    assert.equal(uploads.length, 1);
    const saved = JSON.parse(disk.text!);
    assert.deepEqual(saved.location.profiles.one.queue, [uploads[0]]);
    saved.theme = "light";
    disk.text = JSON.stringify(saved);
    online = true;
    reporter.visible(true);
    await waitFor(() => Boolean(state?.lastSent));
    assert.deepEqual(uploads[0], uploads[1]);
    reject = true;
    await reporter.configure("one", { mode: "query", intervalMinutes: 61 });
    reporter.query();
    await waitFor(() => state?.discarded === 1);
    assert.equal(state?.queued, 0);
    reporter.connect("two", client, "/another-workspace");
    await waitFor(() => state?.scope === "two");
    assert.equal(state?.mode, "off");
    reporter.query();
    await sleep(10);
    assert.equal(uploads.length, 3);
    const document = JSON.parse(disk.text!);
    assert.equal(document.theme, "light");
    assert.deepEqual(document.connections, [connection]);
    assert.equal(document.futurePreference, true);
    const reopened = new SettingsProfile(disk);
    await reopened.load();
    assert.equal((await reopened.readLocation()).profiles.one.mode, "query");
    assert.equal(
      (await reopened.readLocation()).profiles.one.intervalMinutes,
      61,
    );
    await reopened.reset(reopened.revision);
    assert.deepEqual(JSON.parse(disk.text!), { connections: [] });
  } finally {
    await reporter.close();
  }
});
