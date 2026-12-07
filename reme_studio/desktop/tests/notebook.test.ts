import { fileURLToPath } from "node:url";
import { BehaviorController } from "../src/main/behavior.ts";
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import { ClientController } from "../../client/src/controller.ts";
import { Storage } from "../src/main/storage.ts";
import { requestWorkspace } from "../../client/src/workspace.ts";
import type { ReMeClient } from "../../client/src/reme-client.ts";
import type { WorkspaceRequest } from "../../client/src/protocol.ts";
import { clientInfo } from "../../client/tests/fixtures.ts";
import {
  DEFAULT_PROJECT,
  projectLabel,
  projectValue,
} from "../../client/src/notebook.ts";

test("localized project names round trip through IPC with one stable default", async () => {
  const calls: [string, object][] = [];
  const client = {
    request: async (job: string, body: object) => {
      calls.push([job, body]);
      return { success: true, answer: {}, metadata: {} };
    },
  } as unknown as ReMeClient;
  const signal = new AbortController().signal;
  for (const language of ["zh", "en"] as const) {
    assert.equal(
      projectLabel(DEFAULT_PROJECT, language),
      language === "zh" ? "默认" : "default",
    );
    for (const kind of ["todo", "idea"] as const) {
      await requestWorkspace(
        client,
        {
          type: "notebook",
          kind,
          action: "create",
          text: "一句话",
          project: projectValue(
            projectLabel(DEFAULT_PROJECT, language),
            language,
          ),
        },
        signal,
      );
    }
    assert.equal(projectLabel("ReMe", language), "reme");
    assert.equal(projectValue("ReMe", language), "reme");
  }
  assert.equal(calls.length, 4);
  for (const [index, [, body]] of calls.entries())
    assert.deepEqual(body, {
      action: "create",
      kind: index % 2 === 0 ? "todo" : "idea",
      text: "一句话",
      project: "default",
    });
  await requestWorkspace(
    client,
    { type: "notebook", kind: "todo", action: "list", project: "  " },
    signal,
  );
  assert.deepEqual(calls.at(-1), [
    "manage_notebook",
    { kind: "todo", action: "list", project: "default" },
  ]);
  await requestWorkspace(
    client,
    { type: "notebook", kind: "todo", action: "list", order: "created" },
    signal,
  );
  assert.deepEqual(calls.at(-1), [
    "manage_notebook",
    { kind: "todo", action: "list", order: "created" },
  ]);
  await requestWorkspace(
    client,
    { type: "notebook", action: "list_projects", scope: "all" },
    signal,
  );
  assert.deepEqual(calls.at(-1), [
    "manage_notebook",
    { action: "list_projects", scope: "all" },
  ]);
});

test("notebook IPC preserves task patches, explicit clearing and source links", async () => {
  const calls: [string, object][] = [];
  const client = {
    request: async (job: string, body: object) => {
      calls.push([job, body]);
      return { success: true, answer: {}, metadata: {} };
    },
  } as unknown as ReMeClient;
  const signal = new AbortController().signal;
  await requestWorkspace(
    client,
    { type: "notebook", kind: "todo", action: "create", source_idea: "i1" },
    signal,
  );
  await requestWorkspace(
    client,
    {
      type: "notebook",
      kind: "todo",
      action: "update",
      id: "t1",
      status: "in_progress",
      progress_text: "接口完成，测试待补",
    },
    signal,
  );
  await requestWorkspace(
    client,
    {
      type: "notebook",
      kind: "todo",
      action: "update",
      id: "t1",
      due_date: null,
      source_idea: null,
    },
    signal,
  );
  await requestWorkspace(
    client,
    {
      type: "notebook",
      kind: "todo",
      action: "update",
      id: "t1",
      status: "closed",
      close_note: "需求撤销，取消执行",
    },
    signal,
  );
  await requestWorkspace(
    client,
    { type: "notebook", kind: "idea", action: "archive", id: "i1" },
    signal,
  );
  await requestWorkspace(
    client,
    {
      type: "notebook",
      kind: "todo",
      action: "list",
      source_idea: "i1",
      scope: "all",
      offset: 20,
      limit: 20,
    },
    signal,
  );
  assert.deepEqual(calls, [
    ["manage_notebook", { kind: "todo", action: "create", source_idea: "i1" }],
    [
      "manage_notebook",
      {
        kind: "todo",
        action: "update",
        id: "t1",
        status: "in_progress",
        progress_text: "接口完成，测试待补",
      },
    ],
    [
      "manage_notebook",
      {
        kind: "todo",
        action: "update",
        id: "t1",
        due_date: null,
        source_idea: null,
      },
    ],
    [
      "manage_notebook",
      {
        kind: "todo",
        action: "update",
        id: "t1",
        status: "closed",
        close_note: "需求撤销，取消执行",
      },
    ],
    ["manage_notebook", { kind: "idea", action: "archive", id: "i1" }],
    [
      "manage_notebook",
      {
        kind: "todo",
        action: "list",
        source_idea: "i1",
        scope: "all",
        offset: 20,
        limit: 20,
      },
    ],
  ]);
});

test("notebook IPC rejects untrusted fields and invalid actions before HTTP", async () => {
  let called = false;
  const client = {
    request: async () => {
      called = true;
    },
  } as unknown as ReMeClient;
  for (const request of [
    { type: "notebook", action: "list" },
    { type: "notebook", kind: "unknown", action: "list" },
    { type: "notebook", kind: "todo", action: "list_projects" },
    { type: "notebook", kind: "todo", action: "archive", id: "t1" },
    { type: "notebook", kind: "idea", action: "create", text: " " },
    {
      type: "notebook",
      kind: "todo",
      action: "create",
      text: "目标",
      id: "caller-id",
    },
    { type: "notebook", kind: "todo", action: "update", id: "t1" },
    {
      type: "notebook",
      kind: "todo",
      action: "update",
      id: "t1",
      status: "doing",
    },
    {
      type: "notebook",
      kind: "todo",
      action: "update",
      id: "t1",
      status: "done",
    },
    {
      type: "notebook",
      kind: "todo",
      action: "update",
      id: "t1",
      status: "pending",
      close_note: "已完成",
    },
    {
      type: "notebook",
      kind: "todo",
      action: "update",
      id: "t1",
      status: "closed",
      close_note: " ",
    },
    {
      type: "notebook",
      kind: "todo",
      action: "list",
      progress_text: "不能忽略",
    },
    { type: "notebook", kind: "todo", action: "list", limit: 101 },
    { type: "notebook", kind: "todo", action: "list", order: "unknown" },
    { type: "notebook", kind: "idea", action: "list", order: "created" },
    { type: "notebook", action: "list_projects", limit: 20 },
    { type: "notebook", action: "list_projects", scope: "invalid" },
    { type: "notebook", kind: "idea", action: "list_projects" },
    { type: "notebook", kind: "idea", action: "list", offset: -1 },
    { type: "notebook", kind: "idea", action: "list", status: "closed" },
    {
      type: "notebook",
      kind: "todo",
      action: "create",
      text: "目标",
      _allowed_paths: ["/"],
    },
    {
      type: "notebook",
      kind: "idea",
      action: "get",
      id: "i1",
      path: "../outside.json",
    },
  ])
    await assert.rejects(
      requestWorkspace(
        client,
        request as WorkspaceRequest,
        new AbortController().signal,
      ),
    );
  assert.equal(called, false);
});

test("Workspace modules share their default sidebar width and headings", async (t) => {
  const directory = await mkdtemp(path.join(tmpdir(), "reme-notebook-view-"));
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
  const server = await createServer({
    configFile: false,
    root: fileURLToPath(new URL("../../", import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  t.after(async () => {
    await server.close();
    await controller.close();
    await rm(directory, { recursive: true, force: true });
  });
  const { default: Notebook } = await server.ssrLoadModule(
    "/workbench/src/desktop/notebook.tsx",
  );
  const { default: Knowledge } = await server.ssrLoadModule(
    "/workbench/src/desktop/knowledge.tsx",
  );
  const { HostContext } = await server.ssrLoadModule("/workbench/src/host.ts");
  const { TimelineLayout } = await server.ssrLoadModule(
    "/workbench/src/timeline.tsx",
  );
  const { default: DesktopTimeline } = await server.ssrLoadModule(
    "/workbench/src/desktop/timeline.tsx",
  );
  const render = (element: ReturnType<typeof createElement>) =>
    renderToStaticMarkup(
      createElement(
        HostContext.Provider,
        { value: {} },
        createElement(
          TimelineLayout.Provider,
          { value: DesktopTimeline },
          element,
        ),
      ),
    );
  const { default: AgentWorkspace } = await server.ssrLoadModule(
    "/workbench/src/desktop/remy.tsx",
  );
  const { default: Settings } = await server.ssrLoadModule(
    "/workbench/src/desktop/settings.tsx",
  );
  const state = {
    ...controller.state,
    settings: { ...controller.state.settings, language: "zh" as const },
    activePage: "notebook",
    connection: "connected",
    clientInfo: {
      ...clientInfo,
      jobs: [
        ...clientInfo.jobs,
        "manage_notebook",
        "list_workspace",
        "load_file",
      ],
    },
  };
  const notebook = render(createElement(Notebook, { state }));
  const knowledge = render(createElement(Knowledge, { state }));
  const remy = render(
    createElement(AgentWorkspace, { state, onNavigate() {} }),
  );
  const settings = render(
    createElement(Settings, {
      state,
      version: "test",
      companionVisible: false,
      desktop: false,
    }),
  );
  for (const html of [notebook, knowledge, remy, settings]) {
    assert.match(html, /--sidebar-width:256px/);
    assert.match(html, /class="module-sidebar-heading"/);
  }
  assert.match(settings, /class="settings-nav".*连接与服务.*界面与提醒.*维护/s);
  assert.match(settings, /class="desktop-settings-overview".*连接.*已连接/s);
  assert.deepEqual(
    Array.from(
      settings.matchAll(
        /class="desktop-settings-card"[^>]*aria-label="([^"]+)"/g,
      ),
      (match) => match[1],
    ),
    ["连接", "位置", "工作区", "模型", "语音", "外观", "通知", "高级", "关于"],
  );
  assert.match(settings, /id="settings-summary-appearance"[^>]*>跟随系统</);
  assert.doesNotMatch(settings, /mobile-settings-home|界面语言|theme-options/);
  assert.match(knowledge, /class="memory-source-nav"/);
  assert.doesNotMatch(knowledge, /knowledge-source-tabs|mobile-section-menu/);
  assert.match(notebook, /笔记/);
  assert.match(notebook, /class="timeline-pane" data-variant="todo"/);
  assert.doesNotMatch(notebook, /服务未启用/);
  const unavailable = render(
    createElement(Notebook, {
      state: {
        ...state,
        clientInfo: { ...clientInfo, jobs: ["todo", "idea"] },
      },
    }),
  );
  assert.match(unavailable, /服务未启用 manage_notebook/);
  assert.match(notebook, /关闭备注（选填）/);
  assert.match(notebook, /aria-label="调整侧栏宽度"/);
  const collapsed = render(createElement(Notebook, { state, collapsed: true }));
  assert.match(collapsed, /id="sidebar-notebook"[^>]*hidden=""/);
});
