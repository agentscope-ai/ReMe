import assert from "node:assert/strict";
import test from "node:test";
import { BrowserHost, BrowserStorage } from "../src/browser-host.ts";
import { clientInfo, snapshot } from "./fixtures.ts";

import { MemorySettings, useLocalStorage } from "./storage-fixture.ts";

test("browser tabs save only their own settings and receipt changes", async (t) => {
  const storage = useLocalStorage(t);
  const endpoint = "http://127.0.0.1:2333";
  const disk = new MemorySettings();
  const scope = "test-session";
  const initial = new BrowserStorage(endpoint, undefined, disk);
  initial.presentation(scope).receipts.first = {
    userRead: false,
    presented: false,
    snoozeUntil: 123,
  };
  initial.changed();
  await initial.flush();

  const reader = new BrowserStorage(endpoint, undefined, disk);
  const other = new BrowserStorage(endpoint, undefined, disk);
  reader.presentation(scope).receipts.first.userRead = true;
  reader.changed();
  await reader.flush();
  const readerSnapshot = storage.get("reme:presentations");
  assert.equal(disk.text, null);

  await other.profile.preferences({ theme: "dark" });
  other.changed();
  await other.flush();
  assert.equal(storage.get("reme:presentations"), readerSnapshot);

  const receipts = other.presentation(scope).receipts;
  receipts.first.presented = true;
  delete receipts.first.snoozeUntil;
  receipts.second = { userRead: true, presented: true };
  other.changed();
  await other.flush();

  await reader.profile.preferences({ voiceEnabled: false });
  reader.changed();
  await reader.flush();

  const reloaded = new BrowserStorage(endpoint, undefined, disk);
  await reloaded.profile.load();
  assert.equal(reloaded.settings.theme, "dark");
  assert.equal(reloaded.settings.voiceEnabled, false);
  assert.deepEqual(reloaded.presentation(scope).receipts, {
    first: { userRead: true, presented: true },
    second: { userRead: true, presented: true },
  });
});

test("a saved language takes precedence over the cloud default", async (t) => {
  useLocalStorage(t);
  const disk = new MemorySettings();
  const storage = new BrowserStorage(undefined, "en", disk);
  assert.equal(storage.settings.language, "en");
  await storage.profile.preferences({ language: "zh" });
  storage.changed();
  await storage.flush();
  const next = new BrowserStorage(undefined, "en", disk);
  await next.profile.load();
  assert.equal(next.settings.language, "zh");
});

test("saved service addresses override web and mobile defaults after restart", async (t) => {
  useLocalStorage(t);
  const initial = "http://127.0.0.1:2333";
  const remote = "http://192.0.2.10:2444";
  const disk = new MemorySettings();
  const mobile = new BrowserStorage(undefined, undefined, disk);
  assert.equal(mobile.settings.endpoint, initial);
  await mobile.profile.remember(remote, "selfHosted", {});
  mobile.changed();
  await mobile.flush();

  const web = new BrowserStorage(
    "https://studio.example.test",
    undefined,
    disk,
  );
  await web.profile.load();
  assert.equal(web.settings.endpoint, remote);
  await web.profile.preferences({ theme: "dark" });
  web.changed();
  await web.flush();

  const restarted = new BrowserStorage(undefined, undefined, disk);
  await restarted.profile.load();
  assert.equal(restarted.settings.endpoint, remote);
  assert.equal(restarted.settings.theme, "dark");
});

test("web starts on its site default and persists an edited service address", async (t) => {
  useLocalStorage(t);
  const site = "https://studio.example.test";
  const disk = new MemorySettings();
  const web = new BrowserStorage(site, undefined, disk);
  assert.equal(web.settings.endpoint, site);
  await web.profile.remember("https://reme.example.test", "selfHosted", {});
  web.changed();
  await web.flush();

  const restarted = new BrowserStorage(site, undefined, disk);
  await restarted.profile.load();
  assert.equal(restarted.settings.endpoint, "https://reme.example.test");
});

test("browser document and Markdown actions preserve file identity and stay on the page after read failures", async (t) => {
  let stop = () => {};
  t.after(async () => {
    stop();
    await new Promise((resolve) => setImmediate(resolve));
  });
  useLocalStorage(t);
  for (const [key, value] of Object.entries({
    document: Object.assign(new EventTarget(), {
      hidden: false,
      hasFocus: () => true,
    }),
    window: new EventTarget(),
  })) {
    const original = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => {
      if (original) Object.defineProperty(globalThis, key, original);
      else Reflect.deleteProperty(globalThis, key);
    });
  }
  const files: [string, string][] = [];
  const host = new BrowserHost({
    settingsBackend: new MemorySettings(),
    fetchRequest: async (url, init) => {
      const job = new URL(String(url)).pathname.slice(1);
      if (job === "get_client_info")
        return Response.json({ success: true, answer: clientInfo });
      if (job === "watch_agent_session")
        return new Response(
          new ReadableStream({
            start(controller) {
              controller.enqueue(
                new TextEncoder().encode(
                  `data: ${JSON.stringify({ chunk_type: "data", chunk: snapshot() })}\n\n`,
                ),
              );
              init!.signal!.addEventListener(
                "abort",
                () => controller.close(),
                { once: true },
              );
            },
          }),
          { headers: { "Content-Type": "text/event-stream" } },
        );
      assert.ok(["load_file", "read_image"].includes(job), job);
      const { path } = JSON.parse(String(init?.body));
      files.push([job, path]);
      return Response.json(
        path === "deleted.md"
          ? { success: false, answer: "file does not exist" }
          : { success: true, answer: {}, metadata: {} },
      );
    },
  });
  stop = host.start();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(host.snapshot().connection, "connected");
  await host.action({ type: "page.select", page: "remy" });
  assert.ok(await host.action({ type: "document.open", path: "deleted.md" }));
  assert.equal(host.snapshot().activePage, "remy");
  assert.equal(
    await host.action({ type: "document.open", path: "daily/100%#?.md" }),
    null,
  );
  assert.equal(host.snapshot().documentTarget?.path, "daily/100%#?.md");
  await host.action({
    type: "link.open",
    url: "../image%23.png",
    sourcePath: "daily/report.md",
  });
  assert.equal(host.snapshot().documentTarget?.path, "image#.png");
  await host.action({ type: "document.open", path: "LICENSE" });
  assert.equal(host.snapshot().documentTarget?.path, "LICENSE");
  assert.deepEqual(files, [
    ["load_file", "deleted.md"],
    ["load_file", "daily/100%#?.md"],
    ["read_image", "image#.png"],
    ["load_file", "LICENSE"],
  ]);
});

test("an upgrade transfers the previous browser profile once and keeps an explicit forget", async (t) => {
  const local = useLocalStorage(t);
  const disk = new MemorySettings();
  const endpoint = "https://studio.example.test/custom";
  local.set(
    "reme:settings",
    JSON.stringify({ endpoint, connectionMode: "selfHosted", theme: "dark" }),
  );
  const upgraded = new BrowserStorage(undefined, undefined, disk);
  await upgraded.load();
  assert.equal(upgraded.settings.endpoint, endpoint);
  assert.equal(upgraded.settings.connectionMode, "selfHosted");
  assert.equal(upgraded.settings.theme, "dark");
  assert.equal(local.has("reme:settings"), false);
  await upgraded.profile.forget(endpoint);
  const restarted = new BrowserStorage(undefined, undefined, disk);
  await restarted.load();
  assert.equal(restarted.settings.connectionMode, null);
  assert.equal(restarted.settings.theme, "dark");
});
