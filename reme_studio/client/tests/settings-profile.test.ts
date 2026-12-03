import assert from "node:assert/strict";
import test from "node:test";
import { SettingsProfile } from "../src/settings-profile.ts";
import { BrowserStorage } from "../src/browser-host.ts";
import { ClientController } from "../src/controller.ts";
import { MemorySettings, useLocalStorage } from "./storage-fixture.ts";
import { ReMeClient } from "../src/reme-client.ts";
import { clientInfo, message, snapshot } from "./fixtures.ts";

const a = "https://first.hf.space",
  b = "https://second.hf.space";

test("patches preserve external leaves, detect conflicting edits and never repair malformed files", async () => {
  const disk = new MemorySettings();
  disk.text = JSON.stringify({
    theme: "dark",
    future: 1,
    activeEndpoint: a,
    connections: {
      [a]: { mode: "huggingface", label: "original", apiToken: "instance" },
    },
    anchor: { x: 1, y: 2, monitor: "left" },
  });
  const profile = new SettingsProfile(disk);
  await profile.load();
  const edited = JSON.parse(disk.text);
  edited.connections[a].label = "changed externally";
  edited.theme = "light";
  disk.text = JSON.stringify(edited);
  await profile.preferences({ anchor: { x: 3, y: 4 } });
  await profile.remember(a, "huggingface", { platformToken: "platform" });
  const result = JSON.parse(disk.text);
  assert.deepEqual(result, {
    ...edited,
    anchor: { x: 3, y: 4, monitor: "left" },
    connections: {
      [a]: { ...edited.connections[a], platformToken: "platform" },
    },
  });
  await assert.rejects(profile.preferences({ theme: "system" }), {
    key: "settingsConflict",
  });
  const text = disk.text;
  disk.text = "{";
  await assert.rejects(profile.load(), { key: "invalidSettingsJson" });
  await assert.rejects(profile.preferences({ language: "en" }), {
    key: "invalidSettingsJson",
  });
  assert.equal(disk.text, "{");
  disk.text = text;
  await profile.load();
  await profile.preferences({ theme: "system" });
  disk.text = null;
  await assert.rejects(profile.preferences({ language: "en" }), {
    key: "settingsConflict",
  });
  await profile.load();
  assert.equal(profile.settings.connectionMode, null);
});

test("an unsupported active connection leaves ordinary preferences and other records usable", async () => {
  const disk = new MemorySettings();
  disk.text = JSON.stringify({
    theme: "dark",
    activeEndpoint: b,
    connections: { [b]: { mode: "future", extra: true } },
  });
  const profile = new SettingsProfile(disk);
  await profile.load();
  assert.equal(profile.settings.theme, "dark");
  assert.equal(profile.connectionError?.key, "invalidEndpoint");
  await profile.remember(a, "huggingface", {});
  assert.deepEqual(JSON.parse(disk.text).connections[b], {
    mode: "future",
    extra: true,
  });
  assert.equal(profile.connectionError, undefined);
});

test("verified tokens survive a cold start, stay scoped on switch, and disappear on forget", async (t) => {
  useLocalStorage(t);
  const disk = new MemorySettings();
  let expected = a;
  const requests: string[] = [];
  const fetchRequest: typeof fetch = async (input, init) => {
    const url = new URL(String(input));
    const headers = new Headers(init?.headers);
    requests.push(url.origin);
    assert.equal(url.origin, expected);
    const valid =
      headers.get("Authorization") ===
      "Bearer " + (expected === a ? "first" : "second");
    assert.equal(
      headers.get("X-ReMe-API-Token"),
      expected === a ? "private" : null,
    );
    if (!valid) return new Response(null, { status: 401 });
    if (url.pathname === "/watch_agent_session")
      return new Response(
        new ReadableStream({
          start(stream) {
            stream.enqueue(
              new TextEncoder().encode(
                "data:" +
                  JSON.stringify({ chunk_type: "data", chunk: snapshot() }) +
                  "\n\n",
              ),
            );
            init!.signal!.addEventListener("abort", () => stream.close(), {
              once: true,
            });
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } },
      );
    return Response.json({ success: true, answer: clientInfo });
  };
  const make = () =>
    new ClientController(
      new BrowserStorage(undefined, undefined, disk),
      () => {},
      undefined,
      undefined,
      undefined,
      fetchRequest,
    );
  const first = make();
  first.start(false);
  await first.connectTo({
    endpoint: a,
    platformToken: "first",
    token: "private",
  });
  await new Promise((resolve) => setImmediate(resolve));
  await first.close();
  const second = make();
  try {
    await second.initialize();
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(second.state.connection, "connected");
    assert.deepEqual(second.state.savedCredentials, {
      apiToken: true,
      platformToken: true,
    });
    assert.ok(!JSON.stringify(second.state).includes('"private"'));
    const before = disk.text;
    expected = b;
    await assert.rejects(
      second.connectTo({ endpoint: b, platformToken: "wrong" }),
    );
    assert.equal(disk.text, before);
    await second.connectTo({ endpoint: b, platformToken: "second" });
    await new Promise((resolve) => setImmediate(resolve));
    expected = a;
    await second.connectTo({ endpoint: a });
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(second.state.connection, "connected");
    await second.forgetConnection();
    assert.equal(second.state.connection, "unconfigured");
    assert.deepEqual(Object.keys(JSON.parse(disk.text!).connections), [b]);
    assert.equal(JSON.parse(disk.text!).activeEndpoint, undefined);
    assert.ok(requests.includes(a) && requests.includes(b));
  } finally {
    await second.close();
  }
});

test("forgetting the connection in another window preserves an in-flight Remy reply", async (t) => {
  useLocalStorage(t);
  const disk = new MemorySettings();
  disk.text = JSON.stringify({ activeEndpoint: a });
  const opened = Promise.withResolvers<void>();
  const finish = Promise.withResolvers<void>();
  t.mock.method(ReMeClient.prototype, "call", async () => clientInfo);
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (job, _body, signal, receive) => {
      if (job === "watch_agent_session") {
        receive({ chunk_type: "data", chunk: snapshot() });
        await new Promise<void>((resolve) =>
          signal.addEventListener("abort", () => resolve(), { once: true }),
        );
      } else {
        opened.resolve();
        await finish.promise;
        assert.equal(signal.aborted, false);
        receive({
          chunk_type: "data",
          chunk: message({
            role: "assistant",
            content: "Done",
            outcome: "completed",
          }),
        });
      }
    },
  );
  const controller = new ClientController(
    new BrowserStorage(undefined, undefined, disk),
    () => {},
  );
  try {
    await controller.initialize();
    await new Promise((resolve) => setImmediate(resolve));
    const reply = controller.send("hello");
    await opened.promise;
    disk.text = null;
    await assert.rejects(controller.refreshSettings(), {
      key: "stopBeforeEndpoint",
    });
    assert.equal(controller.state.connection, "connected");
    finish.resolve();
    await reply;
    await controller.refreshSettings();
    assert.equal(controller.state.connection, "unconfigured");
  } finally {
    finish.resolve();
    await controller.close();
  }
});
