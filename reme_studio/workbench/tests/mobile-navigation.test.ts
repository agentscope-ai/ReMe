import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import { BrowserStorage } from "../../client/src/browser-host.ts";
import { ClientController } from "../../client/src/controller.ts";
import { ReMeClient } from "../../client/src/reme-client.ts";
import type { StreamChunk } from "../../client/src/protocol.ts";
import { agent, clientInfo, snapshot } from "../../client/tests/fixtures.ts";

test("mobile pages share one global drawer without repeated bottom navigation", async (t) => {
  const controller = new ClientController(new BrowserStorage(), () => {});
  const server = await createServer({
    configFile: false,
    root: fileURLToPath(new URL("../../", import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  t.after(async () => {
    await server.close();
    await controller.close();
  });
  const { default: Workbench } = await server.ssrLoadModule(
    "/workbench/src/mobile/workbench.tsx",
  );
  const { HostContext } = await server.ssrLoadModule("/workbench/src/host.ts");
  for (const language of ["zh", "en"] as const) {
    for (const activePage of [
      "remy",
      "tasks",
      "notebook",
      "knowledge",
      "settings",
    ] as const) {
      const state = {
        ...controller.state,
        settings: { ...controller.state.settings, language },
        connection: "connected",
        activePage,
        clientInfo,
        agents: [agent(), agent("auto_memory")],
      };
      const html = renderToStaticMarkup(
        createElement(
          HostContext.Provider,
          { value: {} },
          createElement(Workbench, { state, version: "test" }),
        ),
      );
      const nav = html.match(
        /<nav class="mobile-global-navigation"[^>]*>(.*?)<\/nav>/s,
      )?.[1];
      assert.ok(nav);
      const drawerTitleId = html.match(
        /<dialog[^>]*id="mobile-navigation"[^>]*aria-labelledby="([^"]+)"/,
      )?.[1];
      assert.ok(drawerTitleId);
      assert.ok(html.includes(`<h2 id="${drawerTitleId}">ReMe</h2>`));
      assert.doesNotMatch(nav, /mobile-drawer-heading/);
      assert.deepEqual(
        [...nav.matchAll(/data-page="([^"]+)"/g)].map((match) => match[1]),
        ["tasks", "notebook", "knowledge", "settings"],
      );
      assert.doesNotMatch(nav, /data-page="remy"|MEMORY\.md/);
      assert.equal([...html.matchAll(/class="mobile-drawer"/g)].length, 1);
      assert.equal(
        [...html.matchAll(/class="titlebar-button mobile-menu-toggle"/g)]
          .length,
        1,
      );
      assert.equal([...html.matchAll(/data-workspace-page="/g)].length, 5);
      assert.doesNotMatch(
        html,
        /mobile-tabbar|mobile-page-picker|mobile-page-menu|mobile-sections|notebook-compact-tabs|workspace-rail|split-handle|desktop-settings-overview/,
      );
      assert.match(html, /data-mobile-view="navigation"/);
      assert.match(
        html,
        language === "zh" ? /版本与更新/ : /Version &amp; updates/,
      );
      if (activePage === "remy") assert.match(html, /class="chat-composer"/);
      if (activePage === "tasks") {
        const tasks = html
          .split('data-workspace-page="tasks"')[1]
          .split('data-workspace-page="notebook"')[0];
        assert.match(tasks, /data-mobile-view="navigation"/);
        assert.match(tasks, /class="mobile-task-directory"/);
        assert.match(
          tasks,
          language === "zh" ? /<span>总览<\/span>/ : /<span>Overview<\/span>/,
        );
        assert.match(tasks, /Auto Memory/);
        const createTask = language === "zh" ? "新建任务" : "New task";
        const createButton = `aria-label="${createTask}"`;
        assert.equal(tasks.split(createButton).length - 1, 1);
        assert.ok(
          tasks.indexOf(createButton) > tasks.indexOf("Proactive Runtime"),
        );
        assert.doesNotMatch(tasks, /class="proactive-overview"/);
      }
      if (activePage === "knowledge") {
        assert.doesNotMatch(html, /knowledge-source-tabs|memory-source-nav/);
        assert.doesNotMatch(html, /id="sidebar-knowledge"/);
        const memory = html
          .split('data-workspace-page="knowledge"')[1]
          .split('data-workspace-page="settings"')[0];
        assert.match(memory, /class="mobile-section-menu"/);
        assert.equal(
          [...memory.matchAll(/<button[^>]*aria-current="page"/g)].length,
          1,
        );
        assert.match(memory, language === "zh" ? /每日记忆/ : /Daily/);
      }
    }
  }
});

test("the recording field distinguishes sending, sliding to cancel and canceling transcription", async (t) => {
  const server = await createServer({
    configFile: false,
    root: fileURLToPath(new URL("../../", import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  t.after(() => server.close());
  const { default: RecordingField } = await server.ssrLoadModule(
    "/workbench/src/mobile/recording-field.tsx",
  );
  const render = (
    phase: "starting" | "recording" | "transcribing",
    canceling = false,
    limited = false,
    canSend = true,
  ) =>
    renderToStaticMarkup(
      createElement(RecordingField, {
        phase,
        canceling,
        limited,
        canSend,
        seconds: 3,
        level: 0.5,
        language: "zh",
        onCancel() {},
      }),
    );
  const recording = render("recording");
  assert.match(recording, /松手发送/);
  assert.match(recording, /上滑取消/);
  assert.match(recording, /0:03/);
  assert.doesNotMatch(recording, /取消发送/);
  const canceling = render("recording", true);
  assert.match(canceling, /松手取消/);
  assert.doesNotMatch(canceling, /松手发送/);
  const transcribing = render("transcribing");
  assert.match(transcribing, /正在识别并发送/);
  assert.match(transcribing, /aria-label="取消发送"/);
  assert.doesNotMatch(transcribing, /松手发送/);
  const starting = render("starting");
  assert.match(starting, /aria-busy="true"/);
  assert.match(starting, /正在准备麦克风/);
  assert.doesNotMatch(starting, /松手发送/);
  assert.match(starting, /上滑取消/);
  assert.match(render("starting", true), /松手取消/);
  const limited = render("recording", false, true);
  assert.match(limited, /录音已达上限/);
  assert.match(limited, /松手发送/);
  assert.match(limited, /上滑取消/);
  assert.match(render("recording", true, true), /松手取消/);
  assert.match(render("recording", true, true), /移回输入框，松手发送/);
  assert.match(render("recording", false, false, false), /松手转为草稿/);
  const draft = render("transcribing", false, false, false);
  assert.match(draft, /正在识别/);
  assert.match(draft, /aria-label="取消"/);
  assert.doesNotMatch(draft, /发送/);
  assert.match(
    render("recording", true, true, false),
    /移回输入框，松手转为草稿/,
  );
});

test("a readable Remy session accepts input after a background error and keeps voice available when stopped", async (t) => {
  const storage = new BrowserStorage();
  t.mock.method(storage, "flush", async () => {});
  const controller = new ClientController(storage, () => {});
  const server = await createServer({
    configFile: false,
    root: fileURLToPath(new URL("../../", import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  let receive: (chunk: StreamChunk) => void = () => {};
  let releaseReply = () => {};
  let aborted = false;
  t.after(async () => {
    releaseReply();
    await controller.close();
    await server.close();
  });
  t.mock.method(ReMeClient.prototype, "call", async (job: string) => {
    assert.equal(job, "service_info");
    return { ...clientInfo, jobs: [...clientInfo.jobs, "asr"] };
  });
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (
      job: string,
      _body: object,
      signal: AbortSignal,
      onChunk: (chunk: StreamChunk) => void,
    ) => {
      if (job === "watch_agent_session") {
        receive = onChunk;
        const current = snapshot();
        current.agent.status = "error";
        current.agent.error = "Unreadable Codex history: session=previous";
        onChunk({ chunk_type: "data", chunk: current });
        await new Promise<void>((resolve) =>
          signal.addEventListener("abort", () => resolve(), { once: true }),
        );
      } else {
        assert.equal(job, "ask_agent");
        const active = snapshot();
        active.agent.status = "active";
        receive({ chunk_type: "data", chunk: active });
        await new Promise<void>((resolve) => {
          releaseReply = resolve;
          signal.addEventListener("abort", () => (aborted = true), {
            once: true,
          });
        });
      }
    },
  );
  const { default: Workbench } = await server.ssrLoadModule(
    "/workbench/src/mobile/workbench.tsx",
  );
  const { HostContext } = await server.ssrLoadModule("/workbench/src/host.ts");
  const render = () =>
    renderToStaticMarkup(
      createElement(
        HostContext.Provider,
        { value: {} },
        createElement(Workbench, {
          state: { ...controller.state },
          version: "test",
        }),
      ),
    );
  const assertVoiceInput = () => {
    const composer = render().match(/<form[^>]*data-recording[^>]*>/)?.[0];
    assert.match(composer ?? "Composer missing", /data-hold-to-talk="true"/);
  };
  controller.setChatVisible(true);
  controller.start();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(controller.state.connection, "connected");
  assert.equal(controller.state.status, "error");
  controller.speech.rendererReady(true, "test-renderer");
  assertVoiceInput();

  const sending = controller.send("Test interruption");
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(controller.state.pending?.streaming, true);
  controller.stopReply();
  assert.equal(aborted, true);
  assert.equal(controller.state.status, "active");
  assertVoiceInput();
  controller.speech.beginCapture("during-stop");
  controller.speech.recording("during-stop");

  releaseReply();
  await sending;
  receive({ chunk_type: "data", chunk: snapshot() });
  assert.equal(controller.state.pending?.streaming, false);
  assert.equal(controller.state.speech.capture?.id, "during-stop");
  assert.equal(controller.state.speech.capture?.phase, "recording");
  controller.speech.cancelCapture("during-stop");
  assertVoiceInput();
  controller.speech.beginCapture("after-stop");
  controller.speech.recording("after-stop");
  assert.equal(controller.state.speech.capture?.phase, "recording");
  controller.speech.cancelCapture("after-stop");
  controller.speech.beginCapture("next-recording");
  assert.equal(controller.state.speech.capture?.id, "next-recording");
});

test("mobile offers a new conversation only when the current Remy history is unreadable", async (t) => {
  const storage = new BrowserStorage();
  t.mock.method(storage, "flush", async () => {});
  const controller = new ClientController(storage, () => {});
  const server = await createServer({
    configFile: false,
    root: fileURLToPath(new URL("../../", import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  t.after(async () => {
    await controller.close();
    await server.close();
  });
  const { default: Workbench } = await server.ssrLoadModule(
    "/workbench/src/mobile/workbench.tsx",
  );
  const { HostContext } = await server.ssrLoadModule("/workbench/src/host.ts");
  const recoveryButton = () =>
    renderToStaticMarkup(
      createElement(
        HostContext.Provider,
        { value: {} },
        createElement(Workbench, {
          state: {
            ...controller.state,
            settings: { ...controller.state.settings, language: "zh" },
          },
          version: "test",
        }),
      ),
    ).includes(">开始新会话</button>");

  const calls = t.mock.method(
    ReMeClient.prototype,
    "call",
    async () => clientInfo,
  );
  let publish!: (chunk: StreamChunk) => void;
  let disconnect!: () => void;
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (
      job: string,
      _body: object,
      signal: AbortSignal,
      receive: typeof publish,
    ) => {
      assert.equal(job, "watch_agent_session");
      publish = receive;
      await new Promise<void>((resolve) => {
        disconnect = resolve;
        signal.addEventListener("abort", () => resolve(), { once: true });
      });
    },
  );
  controller.start();
  await new Promise((resolve) => setImmediate(resolve));
  const current = snapshot([], "current");
  current.agent.status = "error";
  current.agent.error = "Unreadable Codex history: session=previous";
  publish({ chunk_type: "data", chunk: current });
  assert.equal(recoveryButton(), false);

  const unavailable = () =>
    publish({
      chunk_type: "data",
      chunk: { type: "history_unavailable", session_id: "current" },
    });
  unavailable();
  assert.equal(recoveryButton(), true);
  publish({ chunk_type: "data", chunk: current });
  assert.equal(recoveryButton(), false);

  unavailable();
  disconnect();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(controller.state.chatConnection, "reconnecting");
  assert.equal(recoveryButton(), false);
  assert.deepEqual(
    calls.mock.calls.map(({ arguments: args }) => args[0]),
    ["service_info"],
  );
});
