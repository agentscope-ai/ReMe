import assert from "node:assert/strict";
import test from "node:test";
import { SettingsProfile } from "../src/settings-profile.ts";
import { defaultSettings } from "../src/settings.ts";
import { BrowserStorage } from "../src/browser-host.ts";
import { ClientController } from "../src/controller.ts";
import { MemorySettings, useLocalStorage } from "./storage-fixture.ts";
import { ReMeClient } from "../src/reme-client.ts";
import { clientInfo, message, snapshot } from "./fixtures.ts";

const a = "https://first.hf.space",
  b = "https://second.hf.space";

test("mobile starts with remote choices and never loads a desktop launch profile", async () => {
  const disk = new MemorySettings();
  const profile = new SettingsProfile(disk, undefined, false, true);
  await profile.load();
  assert.equal(profile.settings.connectionMode, null);
  const local = defaultSettings.endpoint;
  await assert.rejects(profile.saveConnection(local, "local", {}, true), {
    key: "invalidEndpoint",
  });
  disk.text = JSON.stringify({
    activeEndpoint: a,
    connections: [
      { endpoint: local, mode: "local" },
      { endpoint: a, mode: "huggingface" },
    ],
    localBackend: { cli_args: { config: "proactive" }, env: {} },
  });
  await profile.load();
  assert.deepEqual(Object.keys(profile.connections), [a]);
  assert.equal(profile.settings.endpoint, a);
  assert.equal(profile.localBackend, undefined);
  await profile.reset(profile.revision);
  assert.equal(profile.settings.connectionMode, null);
  assert.deepEqual(JSON.parse(disk.text!), { connections: [] });
});

test("patches preserve external leaves and detect conflicting edits", async () => {
  const disk = new MemorySettings();
  disk.text = JSON.stringify({
    theme: "dark",
    future: 1,
    activeEndpoint: a,
    connections: [
      {
        endpoint: a,
        mode: "huggingface",
        label: "original",
        apiToken: "instance",
      },
    ],
    anchor: { x: 1, y: 2, monitor: "left" },
  });
  const profile = new SettingsProfile(disk);
  await profile.load();
  const edited = JSON.parse(disk.text);
  edited.connections[0].label = "changed externally";
  edited.theme = "light";
  disk.text = JSON.stringify(edited);
  await profile.preferences({ anchor: { x: 3, y: 4 } });
  await profile.saveConnection(
    a,
    "huggingface",
    { platformToken: "platform" },
    true,
  );
  const result = JSON.parse(disk.text);
  assert.deepEqual(result, {
    ...edited,
    anchor: { x: 3, y: 4, monitor: "left" },
    connections: [{ ...edited.connections[0], platformToken: "platform" }],
  });
  await assert.rejects(profile.preferences({ theme: "system" }), {
    key: "settingsConflict",
  });
  const text = disk.text;
  disk.text = "{";
  await profile.load();
  assert.equal(profile.preferenceError?.key, "reconfigureSettings");
  await profile.preferences({ language: "en" });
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

test("built-in desktop connection stays available alongside a saved remote", async () => {
  const disk = new MemorySettings();
  const saved = JSON.stringify({
    activeEndpoint: a,
    connections: [{ endpoint: a, mode: "huggingface" }],
  });
  disk.text = saved;
  const profile = new SettingsProfile(disk, defaultSettings, true);
  await profile.load();
  assert.equal(profile.settings.endpoint, a);
  assert.equal(profile.connections[defaultSettings.endpoint].mode, "local");
  assert.equal(profile.connections[defaultSettings.endpoint].builtIn, true);
  await assert.rejects(profile.forget(defaultSettings.endpoint), {
    key: "invalidAction",
  });
  assert.equal(disk.text, saved);

  await profile.forget(a);
  assert.equal(profile.settings.connectionMode, "local");
  assert.equal(profile.connections[defaultSettings.endpoint].mode, "local");
  assert.deepEqual(JSON.parse(disk.text!).connections, []);
});

test("only the configured desktop local connection is protected from forgetting", async () => {
  const disk = new MemorySettings();
  const endpoint = "http://127.0.0.1:4242";
  const other = defaultSettings.endpoint;
  const saved = JSON.stringify({
    localBackend: { endpoint },
    activeEndpoint: endpoint,
    connections: [
      { endpoint, mode: "local", apiToken: "local-token" },
      { endpoint: other, mode: "local", apiToken: "other-token" },
    ],
  });
  disk.text = saved;
  const profile = new SettingsProfile(disk, defaultSettings, true);
  await profile.load();
  assert.equal(profile.connections[endpoint].builtIn, true);
  assert.equal(profile.connections[endpoint].hasApiToken, true);
  await assert.rejects(profile.forget(endpoint), { key: "invalidAction" });
  assert.equal(disk.text, saved);

  assert.equal(profile.connections[other].builtIn, undefined);
  await profile.forget(other);
  assert.equal(profile.connections[other], undefined);
  assert.equal(profile.settings.endpoint, endpoint);
  assert.deepEqual(JSON.parse(disk.text!).connections, [
    { endpoint, mode: "local", apiToken: "local-token" },
  ]);
});

test("mobile opens connection setup without probing loopback on first launch", async (t) => {
  useLocalStorage(t);
  const storage = new BrowserStorage(undefined, "en", new MemorySettings());
  const calls: string[] = [];
  const controller = new ClientController(
    storage,
    () => {},
    undefined,
    undefined,
    undefined,
    async (url) => {
      calls.push(String(url));
      throw Error("Unexpected network request");
    },
  );
  try {
    await controller.initialize(false);
    assert.equal(controller.state.connection, "unconfigured");
    assert.deepEqual(calls, []);
  } finally {
    await controller.close();
  }
});

test("saving preferences on first launch preserves default connection discovery across restarts", async () => {
  const disk = new MemorySettings();
  const profile = new SettingsProfile(disk);
  await profile.preferences({ language: "en", theme: "dark" });
  assert.equal(profile.hasConnectionSelection, false);
  const restarted = new SettingsProfile(disk);
  await restarted.load();
  assert.equal(restarted.settings.theme, "dark");
  assert.equal(restarted.hasConnectionSelection, false);
  assert.equal(restarted.preferenceError, undefined);
});

test("incompatible settings open offline setup and are replaced only by an explicit reset or a verified connection", async (t) => {
  useLocalStorage(t);
  for (const rejected of [
    "{",
    JSON.stringify({ endpoint: a, apiToken: "old" }),
    JSON.stringify({
      connections: { [a]: { mode: "huggingface", apiToken: "old" } },
    }),
    JSON.stringify({ connections: [{ endpoint: a }, { endpoint: a }] }),
  ]) {
    const disk = new MemorySettings();
    disk.text = rejected;
    const storage = new BrowserStorage(undefined, "en", disk);
    const calls: string[] = [];
    let reachable = false;
    const controller = new ClientController(
      storage,
      () => {},
      undefined,
      undefined,
      undefined,
      async (url, init) => {
        calls.push(String(url));
        assert.equal(new Headers(init?.headers).get("X-ReMe-API-Token"), null);
        return Response.json({
          success: reachable,
          answer: reachable ? { ...clientInfo, jobs: [] } : "offline",
        });
      },
    );
    try {
      await controller.initialize();
      assert.equal(controller.state.connection, "unconfigured");
      assert.deepEqual(calls, []);
      assert.deepEqual(controller.state.connections, {});
      assert.equal(disk.text, rejected);
      const target = {
        type: "connection.add" as const,
        endpoint: b,
        platformToken: "replacement",
      };
      await assert.rejects(controller.updateConnection(target), /offline/);
      assert.equal(disk.text, rejected);
      reachable = true;
      await controller.updateConnection(target);
      assert.equal(controller.state.settings.endpoint, b);
      assert.deepEqual(JSON.parse(disk.text!), {
        activeEndpoint: b,
        connections: [
          { endpoint: b, mode: "huggingface", platformToken: "replacement" },
        ],
      });
      const count = calls.length;
      await controller.resetSettings(controller.state.settingsRevision);
      assert.equal(calls.length, count);
      assert.equal(controller.state.connection, "unconfigured");
      assert.deepEqual(controller.connectionCredentials, {
        apiToken: "",
        platformToken: "",
      });
      assert.deepEqual(JSON.parse(disk.text!), { connections: [] });
    } finally {
      await controller.close();
    }
    const restarted = new SettingsProfile(disk);
    await restarted.load();
    assert.equal(restarted.hasConnectionSelection, true);
    assert.equal(restarted.settings.connectionMode, null);
  }
});

test("reset compares the settings shown on screen and never overwrites an external repair", async () => {
  const disk = new MemorySettings();
  disk.text = "{";
  const profile = new SettingsProfile(disk);
  await profile.load();
  // A forget dialog may still be open when the desktop watcher sees a damaged file.
  await assert.rejects(profile.forget(a), { key: "reconfigureSettings" });
  assert.equal(disk.text, "{");
  const version = profile.revision;
  const repaired = JSON.stringify({
    connections: [{ endpoint: a, mode: "huggingface" }],
    activeEndpoint: a,
  });
  disk.text = repaired;
  await assert.rejects(profile.reset(version), { key: "settingsConflict" });
  await assert.rejects(profile.saveConnection(b, "huggingface", {}, true), {
    key: "settingsConflict",
  });
  await profile.load();
  await assert.rejects(profile.reset(version), { key: "settingsConflict" });
  assert.equal(disk.text, repaired);
  await profile.reset(profile.revision);
  assert.deepEqual(JSON.parse(disk.text!), { connections: [] });
  disk.text = "{";
  await profile.load();
  await profile.reset(profile.revision);
  assert.deepEqual(JSON.parse(disk.text!), { connections: [] });
});

test("removing a connection in another window cannot resurrect it or erase a new selection", async () => {
  const disk = new MemorySettings();
  const first = new SettingsProfile(disk);
  await first.saveConnection(a, "huggingface", {}, true);
  await first.saveConnection(b, "huggingface", {}, false);
  const other = new SettingsProfile(disk);
  await other.load();
  await other.saveConnection(b, "huggingface", {}, true);
  await assert.rejects(first.forget(b), { key: "settingsConflict" });
  await other.forget(a);
  await assert.rejects(first.rename(a, ""), { key: "settingsConflict" });
  assert.deepEqual(JSON.parse(disk.text!), {
    connections: [{ endpoint: b, mode: "huggingface" }],
    activeEndpoint: b,
  });
});

test("an unsupported active connection leaves ordinary preferences and other records usable", async () => {
  const disk = new MemorySettings();
  disk.text = JSON.stringify({
    theme: "dark",
    activeEndpoint: b,
    connections: [{ endpoint: b, mode: "future", extra: true }],
  });
  const profile = new SettingsProfile(disk);
  await profile.load();
  assert.equal(profile.settings.theme, "dark");
  assert.equal(profile.connectionError?.key, "invalidEndpoint");
  await profile.saveConnection(a, "huggingface", {}, true);
  assert.deepEqual(JSON.parse(disk.text).connections[0], {
    endpoint: b,
    mode: "future",
    extra: true,
  });
  assert.equal(profile.connectionError, undefined);
});

test("verified tokens survive a cold start, stay scoped on switch, and disappear on forget", async (t) => {
  useLocalStorage(t);
  const disk = new MemorySettings();
  let expected = a;
  const origins = new Set<string>();
  const fetchRequest: typeof fetch = async (input, init) => {
    const url = new URL(String(input));
    const headers = new Headers(init?.headers);
    origins.add(url.origin);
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
  await first.updateConnection({
    type: "connection.add",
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
    assert.deepEqual(second.state.connections[a], {
      mode: "huggingface",
      name: undefined,
      hasApiToken: true,
      hasPlatformToken: true,
    });
    assert.ok(!JSON.stringify(second.state).includes('"private"'));
    const before = disk.text;
    expected = b;
    await assert.rejects(
      second.updateConnection({
        type: "connection.add",
        endpoint: b,
        activate: true,
        platformToken: "wrong",
      }),
    );
    assert.equal(disk.text, before);
    assert.equal(second.state.settings.endpoint, a);
    await second.updateConnection({
      type: "connection.add",
      endpoint: b,
      activate: true,
      platformToken: "second",
    });
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(second.state.settings.endpoint, b);
    assert.equal(second.state.connection, "connected");
    assert.equal(JSON.parse(disk.text!).activeEndpoint, b);
    await assert.rejects(
      second.updateConnection({ type: "connection.add", endpoint: b + "/" }),
      { key: "connectionExists" },
    );
    await second.updateConnection({
      type: "connection.edit",
      endpoint: b,
      name: "Backup",
    });
    assert.equal(second.state.connections[b].name, "Backup");
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(second.state.settings.endpoint, b);
    expected = a;
    await second.updateConnection({ type: "connection.connect", endpoint: a });
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(second.state.connection, "connected");
    await second.forgetConnection(a);
    assert.equal(second.state.connection, "unconfigured");
    assert.deepEqual(
      JSON.parse(disk.text!).connections.map(
        (row: { endpoint: string }) => row.endpoint,
      ),
      [b],
    );
    assert.equal(JSON.parse(disk.text!).activeEndpoint, undefined);
    await second.close();
    const restarted = make();
    try {
      await restarted.initialize();
      assert.equal(restarted.state.connection, "unconfigured");
      assert.equal(restarted.state.connections[b].name, "Backup");
    } finally {
      await restarted.close();
    }
    assert.deepEqual(origins, new Set([a, b]));
  } finally {
    await second.close();
  }
});

test("forgetting the connection in another window preserves an in-flight Remy reply", async (t) => {
  useLocalStorage(t);
  const disk = new MemorySettings();
  disk.text = JSON.stringify({
    activeEndpoint: a,
    connections: [{ endpoint: a, mode: "huggingface" }],
  });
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
    await controller.updateConnection({
      type: "connection.add",
      endpoint: b,
      name: "Backup",
    });
    assert.equal(controller.state.settings.endpoint, a);
    assert.equal(controller.state.pending?.streaming, true);
    await assert.rejects(
      controller.updateConnection({ type: "connection.connect", endpoint: b }),
      { key: "stopBeforeEndpoint" },
    );
    await assert.rejects(
      controller.resetSettings(controller.state.settingsRevision),
      { key: "stopBeforeEndpoint" },
    );
    await assert.rejects(controller.forgetConnection(a), {
      key: "stopBeforeEndpoint",
    });
    await controller.forgetConnection(b);
    assert.deepEqual(Object.keys(controller.state.connections), [a]);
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
