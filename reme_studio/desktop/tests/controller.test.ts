import { BehaviorController } from "../src/main/behavior.ts";
import assert from "node:assert/strict";
import { readFile, writeFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { ClientController } from "../../client/src/controller.ts";
import { ReMeClient } from "../../client/src/reme-client.ts";
import { Storage } from "../src/main/storage.ts";
import { UiError } from "../../client/src/i18n.ts";
import type {
  AgentSnapshot,
  AgentView,
  AgentMessage,
  StreamChunk,
  SettingsUpdate,
} from "../../client/src/protocol.ts";

import {
  agent,
  message as makeMessage,
  snapshot as makeSnapshot,
  clientInfo,
} from "../../client/tests/fixtures.ts";
const agents: AgentView[] = ["Remy", "monitor"].map((name) =>
  agent(name, name + "-session"),
);
const snapshot = (
  agentName: string,
  messages: AgentMessage[] = [],
): AgentSnapshot => makeSnapshot(messages, agentName + "-session", agentName);

test("document navigation checks current files before leaving the page and ignores stale clicks", async (t) => {
  const directory = await mkdtemp(
    path.join(tmpdir(), "reme-document-navigation-"),
  );
  const controller = new ClientController(new Storage(directory), () => {});
  controller.state.clientInfo = { ...clientInfo, workspace_dir: "/work/reme" };
  t.after(async () => {
    await controller.close();
    await rm(directory, { recursive: true, force: true });
  });
  const calls: unknown[] = [];
  const pending = new Map<string, () => void>();
  t.mock.method(
    controller,
    "workspace",
    async (request: { type: string; path: string }) => {
      calls.push(request);
      if (request.path === "deleted.md") throw new Error("file does not exist");
      if (request.path.startsWith("slow"))
        await new Promise<void>((resolve) =>
          pending.set(request.path, resolve),
        );
      return { success: true, answer: {}, metadata: {} };
    },
  );
  controller.selectPage("remy");
  await assert.rejects(
    controller.openDocument("deleted.md"),
    /file does not exist/,
  );
  assert.equal(controller.state.activePage, "remy");
  assert.equal(controller.state.documentTarget, null);
  await assert.rejects(controller.openDocument("/outside/file.md"), UiError);
  assert.equal(calls.length, 1);
  await controller.openDocument("/work/reme/daily/100%#?.md");
  assert.deepEqual(calls.at(-1), { type: "load", path: "daily/100%#?.md" });
  assert.equal(controller.state.activePage, "knowledge");
  assert.equal(controller.state.documentTarget?.path, "daily/100%#?.md");
  await assert.rejects(controller.openDocument("deleted.md"));
  assert.equal(controller.state.documentTarget?.path, "daily/100%#?.md");
  await controller.openDocument("chart.PNG");
  assert.deepEqual(calls.at(-1), { type: "image", path: "chart.PNG" });
  const slower = controller.openDocument("slow.md");
  await controller.openDocument("LICENSE");
  pending.get("slow.md")!();
  assert.equal(await slower, false);
  assert.equal(controller.state.documentTarget?.path, "LICENSE");
  const abandoned = controller.openDocument("slow-other.md");
  controller.selectPage("remy");
  pending.get("slow-other.md")!();
  assert.equal(await abandoned, false);
  assert.equal(controller.state.activePage, "remy");
  for (const navigate of [
    () => controller.selectAgent("Remy"),
    () => controller.setChatVisible(false),
  ]) {
    const loading = controller.openDocument("slow-navigation.md");
    navigate();
    pending.get("slow-navigation.md")!();
    assert.equal(await loading, false);
    assert.equal(controller.state.activePage, "remy");
  }
});

test("background transparency defaults off, persists both choices and rejects invalid updates", async (t) => {
  const directory = await mkdtemp(path.join(tmpdir(), "reme-appearance-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  await writeFile(
    path.join(directory, "settings.json"),
    JSON.stringify({ language: "en", theme: "dark" }),
  );
  const storage = new Storage(directory);
  assert.equal(storage.settings.transparentBackground, false);
  await storage.load();
  assert.equal(storage.settings.transparentBackground, false);
  const manifest = JSON.parse(
    await readFile(
      new URL("../assets/remy/manifest.json", import.meta.url),
      "utf8",
    ),
  );
  const controller = new ClientController(
    storage,
    () => {},
    new BehaviorController(manifest),
  );
  t.after(() => controller.close());
  for (const transparentBackground of [true, false]) {
    await controller.settings({ transparentBackground });
    assert.equal(
      controller.state.settings.transparentBackground,
      transparentBackground,
    );
    const restored = new Storage(directory);
    await restored.load();
    assert.equal(
      restored.settings.transparentBackground,
      transparentBackground,
    );
    assert.equal(restored.settings.theme, "dark");
    assert.equal(restored.settings.language, "en");
  }
  await assert.rejects(
    controller.settings({
      transparentBackground: "true",
    } as unknown as SettingsUpdate),
    (error: unknown) =>
      error instanceof UiError && error.key === "invalidTransparency",
  );
  assert.equal(controller.state.settings.transparentBackground, false);
  const endpoint = controller.state.settings.endpoint;
  await assert.rejects(
    controller.settings({
      endpoint: "http://localhost:2444",
    } as SettingsUpdate),
    (error: unknown) =>
      error instanceof UiError && error.key === "invalidAction",
  );
  assert.equal(controller.state.settings.endpoint, endpoint);
});

test("animation playback waits for the companion renderer before starting its timeout", async (t) => {
  const directory = await mkdtemp(path.join(tmpdir(), "reme-animation-ready-"));
  const manifest = JSON.parse(
    await readFile(
      new URL("../assets/remy/manifest.json", import.meta.url),
      "utf8",
    ),
  );
  const controller = new ClientController(
    new Storage(directory),
    () => {},
    new BehaviorController(manifest),
  );
  t.after(async () => {
    await controller.close();
    await rm(directory, { recursive: true, force: true });
  });
  t.mock.timers.enable({ apis: ["Date"] });
  controller.state.connection = "connected";

  controller.preview("happy");
  t.mock.timers.tick(6000);
  controller.setCompanionReady(false);
  assert.equal(controller.state.behavior.animation.clip, "idle");

  controller.setCompanionReady(true);
  assert.equal(controller.state.behavior.animation.clip, "happy");
  const { id } = controller.state.behavior.animation;
  controller.reportPlayback(id, "started");
  assert.equal(controller.state.behavior.animation.id, id);

  controller.reportPlayback(id, "failed");
  assert.equal(controller.state.behavior.animation.clip, "idle");
});

test("authoritative subscriptions reconcile replies and endpoint changes respect child turns", async (t) => {
  const directory = await mkdtemp(path.join(tmpdir(), "reme-controller-"));
  const manifest = JSON.parse(
    await readFile(
      new URL("../assets/remy/manifest.json", import.meta.url),
      "utf8",
    ),
  );
  const listeners = new Map<string, (chunk: StreamChunk) => void>();
  const calls: string[] = [];
  let holdChild = false;
  let waiting = false;
  let completeClear: (() => void) | undefined;
  let taskStream: ((chunk: StreamChunk) => void) | undefined;
  let latestTask = snapshot("monitor");
  const taskRequests: Array<string | undefined> = [];
  let backendInfo = {
    ...clientInfo,
    jobs: [...clientInfo.jobs, "list_agents", "asr", "tts"],
    asr: true,
    tts: true,
  };
  t.mock.method(ReMeClient.prototype, "call", async (job: string) => {
    calls.push(job);
    if (job === "list_agents") return { items: agents };
    if (job === "create_chat_session")
      return new Promise<void>((resolve) => {
        completeClear = resolve;
      });
    assert.equal(job, "service_info");
    return backendInfo;
  });
  const untilAbort = (signal: AbortSignal) =>
    new Promise<void>((resolve) => {
      if (signal.aborted) resolve();
      else signal.addEventListener("abort", () => resolve(), { once: true });
    });
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (
      job: string,
      body: { agent_name?: string; run_id?: string },
      signal: AbortSignal,
      receive: (chunk: StreamChunk) => void,
    ) => {
      const agentName = body.agent_name ?? "Remy";
      if (job === "watch_agent_session") {
        listeners.set(agentName, receive);
        receive({
          chunk_type: "data",
          chunk: agentName === "monitor" ? latestTask : snapshot(agentName),
        });
        await untilAbort(signal);
      } else {
        receive({
          chunk_type: "data",
          chunk: makeMessage({
            session_id:
              agentName === "Remy" ? "Remy-session" : "monitor-session",
            turn_id: "turn",
            content: "",
            completed: false,
            outcome: null,
          }),
        });
        if (agentName !== "Remy") {
          taskRequests.push(body.run_id);
          taskStream = receive;
          if (holdChild) await untilAbort(signal);
        }
        receive({
          chunk_type: "data",
          chunk: makeMessage({
            session_id:
              agentName === "Remy" ? "Remy-session" : "monitor-session",
            turn_id: "turn",
            content: "Answer",
            outcome: waiting ? "waiting" : "completed",
          }),
        });
      }
    },
  );
  const controller = new ClientController(
    new Storage(directory),
    () => {},
    new BehaviorController(manifest),
  );
  t.after(async () => {
    await controller.close();
    await rm(directory, { recursive: true, force: true });
  });
  controller.start();
  assert.equal(controller.state.clientInfo, null);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(controller.state.connection, "connected");
  assert.deepEqual(controller.state.clientInfo, backendInfo);
  assert.equal(controller.state.speech.asr, true);
  assert.equal(controller.state.speech.tts, true);
  await controller.send("Hello");
  // A command outcome never creates a second display transcript.
  assert.equal(controller.state.pending?.outcome, "completed");
  assert.equal("items" in controller.state.pending!, false);
  const message = makeMessage({
    id: "reply",
    session_id: "Remy-session",
    content: "Answer",
  });
  const observed = t.mock.method(controller.speech, "observe");
  listeners.get("Remy")!({
    chunk_type: "data",
    chunk: snapshot("Remy", [message]),
  });
  assert.equal(controller.state.pending, null);
  assert.equal(controller.state.messages[0].id, "reply");
  assert.equal(observed.mock.calls.length, 1);
  assert.deepEqual(calls, ["service_info", "list_agents"]);

  waiting = true;
  await controller.send("Wait for confirmation");
  assert.equal(controller.state.pending?.outcome, "waiting");
  assert.equal(controller.state.pending?.error, undefined);
  waiting = false;

  controller.selectAgent("monitor");
  const result = makeMessage({
    id: "native-result",
    session_id: "monitor-session",
    turn_id: "native-turn",
    content: "Task result",
  });
  for (const phase of [
    "working",
    "failed",
    "interrupted",
    "completed",
  ] as const) {
    listeners.get("monitor")!({
      chunk_type: "data",
      chunk: {
        ...snapshot("monitor", [result]),
        activities: {
          monitor: {
            source: "task",
            phase,
            turn_id: "batch",
            session_id: phase === "completed" ? "monitor-session" : "",
            tool: null,
            started_at: "2026-11-24T03:00:00Z",
          },
        },
      },
    });
    assert.deepEqual(
      controller.state.messages.map(({ id, completed }) => [id, completed]),
      [["native-result", true]],
    );
    assert.equal(
      controller.state.taskRunStatus?.tone,
      phase === "completed"
        ? undefined
        : phase === "working"
          ? "working"
          : "error",
    );
  }
  const active = snapshot("monitor", [result]);
  active.agent.status = "active";
  active.agent.run_id = "original-run";
  listeners.get("monitor")!({ chunk_type: "data", chunk: active });
  await controller.send("Current progress?");
  assert.equal(controller.state.sessionId, "monitor-session");
  assert.equal(controller.state.pending?.sessionId, "monitor-session");
  assert.deepEqual(
    controller.state.messages.map((message) => message.content),
    ["Task result", "Current progress?", "Answer"],
  );
  assert.equal(controller.state.messages[2].completed, true);
  listeners.get("monitor")!({ chunk_type: "data", chunk: active });
  assert.equal(controller.state.messages[2].content, "Answer");
  holdChild = true;
  const sending = controller.send("Check task");
  taskStream!({
    chunk_type: "data",
    chunk: makeMessage({
      session_id: "monitor-session",
      content: "Live progress",
      completed: false,
      outcome: null,
    }),
  });
  assert.equal(controller.state.messages[2].content, "Live progress");
  await assert.rejects(
    controller.send("Another question"),
    (error: unknown) => error instanceof UiError && error.key === "busy",
  );
  await controller.storage.profile.saveConnection(
    "http://127.0.0.1:2444",
    "local",
    {},
    false,
  );
  await assert.rejects(
    controller.updateConnection({
      type: "connection.connect",
      endpoint: "http://127.0.0.1:2444",
    }),
    (error: unknown) =>
      error instanceof UiError && error.key === "stopBeforeEndpoint",
  );
  const nextRun = makeSnapshot([], "next-session", "monitor");
  nextRun.agent.run_id = "next-run";
  nextRun.latest_task_run_id = "next-run";
  latestTask = nextRun;
  listeners.get("monitor")!({
    chunk_type: "data",
    chunk: { ...active, latest_task_run_id: "next-run" },
  });
  assert.equal(controller.state.sessionId, "monitor-session");
  assert.equal(controller.state.taskRunId, "original-run");
  assert.equal(controller.state.messages[0].content, "Task result");
  assert.equal(controller.state.newerTaskRun, true);
  assert.throws(() => controller.selectLatestTaskSession(), UiError);
  controller.stopReply();
  await sending;
  holdChild = false;
  await controller.send("Continue the original conversation");
  assert.equal(taskRequests.at(-1), "original-run");
  assert.equal(controller.state.newerTaskRun, true);
  controller.selectLatestTaskSession();
  assert.equal(controller.state.taskRunId, "next-run");
  assert.equal(controller.state.newerTaskRun, false);

  controller.selectPage("remy");
  assert.equal(controller.state.selectedAgentName, "Remy");
  assert.equal(controller.state.sessionId, "Remy-session");
  controller.selectPage("tasks");
  assert.equal(controller.state.selectedAgentName, "Remy");
  controller.selectAgent("monitor");
  assert.equal(controller.state.selectedAgentName, "monitor");
  const load = t.mock.method(controller, "workspace", async () => ({
    success: true,
    answer: {},
    metadata: {},
  }));
  await controller.openDocument("notes.md");
  load.mock.restore();
  assert.equal(controller.state.activePage, "knowledge");
  controller.openItem({
    kind: "mail",
    agentName: "monitor",
    id: "task-mail",
  });
  assert.equal(controller.state.activePage, "tasks");
  assert.deepEqual(controller.state.focusTarget, {
    kind: "mail",
    agentName: "monitor",
    id: "task-mail",
  });
  controller.openItem({ kind: "message", id: "reminder" });
  assert.equal(controller.state.activePage, "remy");
  assert.equal(controller.state.selectedAgentName, "Remy");
  controller.setChatVisible(false);
  const chatSnapshot = makeSnapshot([], "Remy-session");
  listeners.get("Remy")!({
    chunk_type: "data",
    chunk: {
      ...chatSnapshot,
      agent: { ...chatSnapshot.agent, status: "active" },
    },
  });
  assert.equal(controller.state.status, "active");
  assert.equal(Boolean(controller.state.pending?.streaming), false);
  const clearing = controller.newSession();
  await new Promise((resolve) => setImmediate(resolve));
  assert.ok(completeClear);
  backendInfo = {
    ...backendInfo,
    workspace_dir: "/new-workspace",
    timezone: "UTC",
  };
  await controller.updateConnection({
    type: "connection.connect",
    endpoint: "http://127.0.0.1:2444",
  });
  assert.equal(controller.state.clientInfo, null);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(controller.state.clientInfo, backendInfo);
  await controller.send("Keep this new endpoint's reply");
  const pending = controller.state.pending;
  assert.ok(pending);
  completeClear();
  await assert.rejects(
    clearing,
    (error: unknown) =>
      error instanceof UiError && error.key === "sessionUnavailable",
  );
  assert.equal(controller.state.pending, pending);
});

test("unreadable Remy history waits for a user request and recovers on the same subscription", async (t) => {
  const directory = await mkdtemp(path.join(tmpdir(), "reme-history-"));
  const controller = new ClientController(new Storage(directory), () => {});
  t.after(async () => {
    await controller.close();
    await rm(directory, { recursive: true, force: true });
  });
  const rotations: unknown[] = [];
  let publish!: (chunk: StreamChunk) => void;
  t.mock.method(
    ReMeClient.prototype,
    "call",
    async (job: string, body: unknown) => {
      if (job === "service_info") return clientInfo;
      assert.equal(job, "create_chat_session");
      rotations.push(body);
      return {};
    },
  );
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (
      job: string,
      _body: unknown,
      signal: AbortSignal,
      receive: typeof publish,
    ) => {
      assert.equal(job, "watch_agent_session");
      publish = receive;
      receive({
        chunk_type: "data",
        chunk: { type: "history_unavailable", session_id: "old" },
      });
      await new Promise<void>((resolve) =>
        signal.addEventListener("abort", () => resolve(), { once: true }),
      );
    },
  );
  controller.start();
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(rotations, []);
  publish({ chunk_type: "data", chunk: { type: "heartbeat" } });
  assert.equal(controller.state.unreadableSessionId, "old");
  assert.equal(controller.state.connection, "connected");
  assert.equal(controller.state.chatConnection, "error");
  await assert.rejects(controller.send("hello"), { key: "sessionUnavailable" });
  await controller.newSession(controller.state.unreadableSessionId);
  assert.deepEqual(rotations, [{ expected_session_id: "old" }]);
  publish({ chunk_type: "data", chunk: makeSnapshot([], "new") });
  assert.equal(controller.state.connection, "connected");
  assert.equal(controller.state.sessionId, "new");
  assert.equal(controller.state.unreadableSessionId, undefined);
  assert.equal(controller.state.connectionError, "");
});

test("desktop defaults to the local service and restores a saved remote on upgrade", async (t) => {
  const directory = await mkdtemp(path.join(tmpdir(), "reme-settings-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const fresh = new Storage(directory);
  await fresh.load();
  fresh.changed();
  await fresh.flush();
  const restored = new Storage(directory);
  await restored.load();
  assert.equal(restored.settings.connectionMode, "local");

  const endpoint = "https://owner-reme.hf.space";
  await writeFile(
    path.join(directory, "settings.json"),
    JSON.stringify({
      activeEndpoint: endpoint,
      connections: [{ endpoint, mode: "huggingface" }],
    }),
  );
  await restored.load();
  assert.equal(restored.settings.connectionMode, "huggingface");
  assert.equal(restored.settings.endpoint, endpoint);
});

test("independent settings writers merge unrelated changes and reject conflicting values", async (t) => {
  const directory = await mkdtemp(path.join(tmpdir(), "reme-writers-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const first = new Storage(directory).profile,
    second = new Storage(directory).profile;
  await Promise.all([
    first.preferences({ theme: "dark" }),
    second.preferences({ language: "en" }),
  ]);
  const read = async () =>
    JSON.parse(await readFile(path.join(directory, "settings.json"), "utf8"));
  assert.deepEqual(await read(), { theme: "dark", language: "en" });
  await Promise.all([first.load(), second.load()]);
  const edits = await Promise.allSettled([
    first.preferences({ theme: "system" }),
    second.preferences({ theme: "light" }),
  ]);
  assert.deepEqual(edits.map((e) => e.status).sort(), [
    "fulfilled",
    "rejected",
  ]);
  const rejected = edits.find((e) => e.status === "rejected");
  assert.equal(rejected?.reason.key, "settingsConflict");
});

test("the existing desktop settings file restores the verified URL and preserves other fields", async (t) => {
  const directory = await mkdtemp(path.join(tmpdir(), "reme-upgrade-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const file = path.join(directory, "settings.json");
  const endpoint = "https://owner.hf.space";
  await writeFile(
    file,
    JSON.stringify({
      activeEndpoint: endpoint,
      connections: [{ endpoint, mode: "selfHosted" }],
      theme: "dark",
      extension: 9,
    }),
  );
  const storage = new Storage(directory);
  await storage.load();
  assert.equal(storage.settings.endpoint, endpoint);
  assert.equal(storage.settings.connectionMode, "selfHosted");
  await storage.profile.forget(endpoint);
  await storage.load();
  assert.equal(storage.settings.connectionMode, "local");
  assert.equal(storage.settings.theme, "dark");
  assert.equal(JSON.parse(await readFile(file, "utf8")).extension, 9);
});
