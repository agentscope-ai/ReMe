import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { BookOpen, Clock, Plug } from "lucide-react";
import { createServer } from "vite";
import { flowAnchor, sourceIcon, sourceLabel } from "../src/proactive/flow.ts";
import {
  connections,
  illustrativeConnections,
  port,
  sourceState,
  transitionConnections,
} from "../src/proactive/topology.ts";
import type { OverviewTransition } from "../../client/src/wire.ts";
import { overviewFixture, proactiveState } from "./proactive-fixtures.ts";

const action = (
  type: OverviewTransition["type"],
  fields: Partial<OverviewTransition> = {},
): OverviewTransition => ({
  id: "action",
  type,
  occurred_at: "2026-11-30T06:16:05Z",
  source_id: null,
  agent_name: "auto_memory",
  target_agent: null,
  event_ids: [],
  run_id: null,
  run_ids: [],
  delivery_id: null,
  message_id: null,
  paths: [],
  ...fields,
});

test("source wiring follows many-to-many subscriptions without inventing unknown recipients", () => {
  const overview = overviewFixture();
  overview.sources[0].runtime_names = [
    "auto_memory",
    "auto_fin",
    "missing",
    "auto_memory",
  ];
  const routes = connections(overview);
  const source = routes.filter(
    (route) => route.sourceId === overview.sources[0].source_id,
  );
  assert.deepEqual(
    source.map((route) => route.to),
    [port("inbox", "auto_memory"), port("inbox", "auto_fin")],
  );
  assert.equal(new Set(routes.map((route) => route.id)).size, routes.length);
  assert.equal(routes.filter((route) => route.kind === "delivery").length, 4);
  assert.equal(routes.filter((route) => route.kind === "reminder").length, 1);
  overview.sources[0].runtime_names = [];
  assert.equal(
    connections(overview).filter(
      (route) => route.sourceId === overview.sources[0].source_id,
    ).length,
    0,
  );
  assert.equal(
    connections(overview).filter((route) => route.kind === "delivery").length,
    4,
    "disconnecting a source preserves runtime outboxes",
  );
});

test("pausing preserves configured wiring and distinguishes unavailable sources", () => {
  const overview = overviewFixture();
  const source = overview.sources[0];
  source.enabled = false;
  assert.equal(sourceState(source), "paused");
  assert.equal(
    connections(overview).find((route) => route.sourceId === source.source_id)
      ?.enabled,
    false,
  );
  source.enabled = true;
  source.available = false;
  assert.equal(sourceState(source), "unavailable");
  source.available = true;
  source.last_error = "Connection failed";
  assert.equal(sourceState(source), "error");
  source.last_error = null;
  assert.equal(sourceState(source), "enabled");
  source.enabled = null;
  assert.equal(sourceState(source), "unknown");
});

test("transfers target only the confirmed source, recipient and processing boundary", () => {
  const overview = overviewFixture();
  const routes = connections(overview);
  const admitted = transitionConnections(
    action("event_admitted", { source_id: overview.sources[1].source_id }),
    routes,
  );
  assert.equal(
    admitted.length,
    1,
    "a source's other subscriber must not flash",
  );
  assert.equal(admitted[0].agentName, "auto_memory");
  assert.deepEqual(transitionConnections(action("event_admitted"), routes), []);
  assert.deepEqual(
    transitionConnections(
      action("event_admitted", { source_id: "unknown" }),
      routes,
    ),
    [],
  );
  assert.equal(
    transitionConnections(action("input_claimed"), routes)[0].kind,
    "claim",
  );
  assert.equal(
    transitionConnections(
      action("input_claimed", { agent_name: "Remy" }),
      routes,
    )[0].kind,
    "process",
  );
  assert.equal(
    transitionConnections(action("notification_prepared"), routes)[0].kind,
    "output",
  );
  assert.deepEqual(
    transitionConnections(
      action("notification_delivered", { target_agent: "other" }),
      routes,
    ),
    [],
  );
  assert.equal(
    transitionConnections(
      action("notification_delivered", { target_agent: "Remy" }),
      routes,
    )[0].kind,
    "delivery",
  );
  assert.equal(
    transitionConnections(
      action("reminder_sent", { agent_name: "Remy" }),
      routes,
    )[0].kind,
    "reminder",
  );
  for (const type of [
    "input_released",
    "input_processed",
    "run_completed",
    "run_failed",
    "workspace_read",
    "record_committed",
  ] as const)
    assert.deepEqual(
      transitionConnections(action(type), routes),
      [],
      `${type} does not imply a notification or reminder`,
    );
});

test("port coordinates account for zoom and scrolled canvas origins", () => {
  assert.deepEqual(
    flowAnchor(
      { left: 160, top: -20, width: 40, height: 20 },
      { left: 100, top: -100, width: 400, height: 600 },
      { width: 200, height: 300 },
    ),
    { x: 40, y: 45 },
  );
});

test("illustrative transfers follow one enabled subscription without changing workflow facts", () => {
  const overview = overviewFixture();
  const before = structuredClone(overview);
  const routes = connections(overview);
  const selected = illustrativeConnections(routes, 0);
  assert.deepEqual(
    selected.map((route) => route.kind),
    ["source", "claim", "output", "delivery", "process", "reminder"],
  );
  assert.ok(selected.every((route) => route.enabled));
  assert.ok(
    selected
      .filter((route) => route.agentName)
      .every((route) => route.agentName === selected[0].agentName),
  );
  assert.deepEqual(
    illustrativeConnections(
      routes.filter((route) => route.kind !== "source"),
      0,
    ),
    [],
  );
  assert.deepEqual(
    illustrativeConnections(
      routes.map((route) => ({ ...route, enabled: false })),
      0,
    ),
    [],
  );
  assert.deepEqual(overview, before);
});

test("preset sources retain distinct icons with a default for custom subscriptions", () => {
  const source = {
    source_id: "preset:screen_capture_cron",
    name: "Collect desktop screenshots.",
  };
  assert.equal(sourceLabel(source, "zh"), "屏幕截图");
  assert.equal(sourceLabel({ ...source, name: "我的屏幕" }, "en"), "我的屏幕");
  const ids = [
    "screen_capture_cron",
    "codex_dialogue_cron",
    "claude_code_dialogue_cron",
    "finance_news_cron",
    "gold_quotes_cron",
    "oil_quotes_cron",
    "btc_quotes_cron",
    "nasdaq_quotes_cron",
    "auto_dream_personal_cron",
  ];
  assert.equal(
    new Set(
      ids.map((id) =>
        sourceIcon({ source_id: `preset:${id}`, trigger_type: "event" }),
      ),
    ).size,
    ids.length,
  );
  assert.equal(
    sourceIcon({ source_id: "source_custom", trigger_type: "event" }),
    Plug,
  );
  assert.equal(
    sourceIcon({ source_id: "time:briefing", trigger_type: "time" }),
    Clock,
  );
  assert.equal(
    sourceLabel({ source_id: "time:tech_news", name: "tech_news" }, "en"),
    "Tech News",
  );
  for (const [name, category, zh] of [
    ["personal", "Personal", "个人记忆整理"],
    ["procedural", "Procedural", "方法记忆整理"],
    ["wiki", "Wiki", "知识记忆整理"],
  ]) {
    const source = {
      source_id: `preset:auto_dream_${name}_cron`,
      name: `Deliver changed auto_memory daily records to ${category} memory.`,
    };
    assert.equal(sourceIcon({ ...source, trigger_type: "event" }), BookOpen);
    assert.equal(sourceLabel(source, "zh"), zh);
    assert.equal(sourceLabel(source, "en"), `${category} memory`);
    assert.equal(
      sourceLabel({ ...source, name: "我的日记" }, "en"),
      "我的日记",
    );
  }
});

test("three-layer overview and grouped navigation preserve queue and liveness facts", async (t) => {
  const server = await createServer({
    configFile: false,
    root: fileURLToPath(new URL("../../", import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  t.after(() => server.close());
  const { default: Overview } = await server.ssrLoadModule(
    "/workbench/src/proactive/index.tsx",
  );
  const { default: Sidebar } = await server.ssrLoadModule(
    "/workbench/src/desktop/task-sidebar.tsx",
  );
  const { default: SourceEditor } = await server.ssrLoadModule(
    "/workbench/src/proactive/source-editor.tsx",
  );
  const { default: MobileWorkbench } = await server.ssrLoadModule(
    "/workbench/src/mobile/workbench.tsx",
  );
  const { default: MobileOverview } = await server.ssrLoadModule(
    "/workbench/src/mobile/task-overview.tsx",
  );
  const { runtimePhase } = await server.ssrLoadModule(
    "/workbench/src/proactive/status.tsx",
  );
  const { HostContext } = await server.ssrLoadModule("/workbench/src/host.ts");
  const state = proactiveState();
  const render = (component: unknown, props: Record<string, unknown>) =>
    renderToStaticMarkup(
      createElement(
        HostContext.Provider,
        { value: {} },
        createElement(component as never, props),
      ),
    );
  const page = render(Overview, { state, onSelect() {} });
  assert.equal((page.match(/class="flow-layer"/g) ?? []).length, 3);
  assert.equal((page.match(/class="flow-source-card"/g) ?? []).length, 9);
  assert.equal((page.match(/class="flow-runtime-card"/g) ?? []).length, 4);
  assert.equal((page.match(/class="flow-runtime-pipeline"/g) ?? []).length, 4);
  assert.match(page, /data-working="true"/);
  assert.doesNotMatch(
    page,
    /flow-drawer|flow-stage-toggle|aria-hidden="true" inert/,
  );
  assert.match(page, /<strong title="Auto Memory">Auto Memory<\/strong>/);
  assert.match(page, /<strong title="Auto Fin">Auto Fin<\/strong>/);
  assert.doesNotMatch(page, /aria-label="添加来源"/);
  assert.match(page, /收件箱与提醒/);
  assert.match(page, /示意动画 · 每 5 秒/);
  assert.match(page, /data-priority="P0" data-pending="true">P0<b>1<\/b>/);
  assert.match(page, /data-priority="P1">P1<b>0<\/b>/);
  assert.match(page, /data-priority="P2" data-pending="true">P2<b>1<\/b>/);
  assert.match(page, /web_search/);
  for (const empty of [false, true]) {
    const mobile = structuredClone(state);
    if (empty) mobile.proactive!.overview!.sources = [];
    const html = render(MobileWorkbench, {
      state: mobile,
      version: "test",
    });
    assert.match(html, /mobile-task-directory/);
    assert.doesNotMatch(html, /task-sidebar|class="proactive-overview"/);
    const mobileOverview = render(MobileOverview, {
      state: mobile,
      onSelect() {},
    });
    assert.doesNotMatch(mobileOverview, /flow-canvas|flow-runtime-pipeline/);
    assert.equal(
      (mobileOverview.match(/aria-label="添加来源"/g) ?? []).length,
      1,
    );
    assert.doesNotMatch(mobileOverview, /aria-label="新建任务"/);
  }
  const collapsedOverview = render(Overview, {
    state,
    onSelect() {},
    showCreateActions: true,
  });
  assert.match(collapsedOverview, /aria-label="添加来源"/);
  assert.equal(
    (page.match(/class="flow-runtime-foot"/g) ?? []).length,
    2,
    "only current tools and schedules add a runtime footer",
  );
  const expanded = structuredClone(state);
  const overview = expanded.proactive!.overview!;
  const dreams = [
    "auto_dream_personal",
    "auto_dream_procedural",
    "auto_dream_wiki",
  ];
  for (const name of dreams)
    overview.agents.push({ ...overview.agents[0], agent_name: name });
  for (const name of dreams)
    overview.sources.push({
      ...overview.sources[0],
      source_id: `preset:${name}_cron`,
      name,
      runtime_names: [name],
    });
  overview.agents[0].status = "error";
  overview.agents[0].error = "Execution failed";
  overview.agents[1].error = "Earlier failure";
  const expandedPage = render(Overview, { state: expanded, onSelect() {} });
  assert.equal(
    (expandedPage.match(/class="flow-runtime-card"/g) ?? []).length,
    7,
  );
  assert.equal(
    connections(overview).filter((route) =>
      route.sourceId?.startsWith("preset:auto_dream_"),
    ).length,
    3,
  );
  const failedCard = expandedPage.match(
    /<article[^>]*data-error="true"[\s\S]*?<\/article>/,
  )?.[0];
  assert.ok(failedCard);
  assert.equal((failedCard.match(/>异常</g) ?? []).length, 1);
  assert.doesNotMatch(failedCard, /flow-runtime-foot/);
  assert.match(expandedPage, /data-paused="true" data-error="false"/);
  expanded.proactive!.live = false;
  assert.doesNotMatch(
    render(Overview, { state: expanded, onSelect() {} }),
    /data-error="true"/,
    "a disconnected snapshot does not present a historical error as live",
  );
  state.proactive!.live = false;
  const stale = render(Overview, { state, onSelect() {} });
  assert.doesNotMatch(stale, /data-working="true"/);
  assert.match(stale, /data-animate="false"/);
  assert.match(stale, /保留最后状态/);
  assert.doesNotMatch(stale, /web_search/);
  state.proactive!.overview!.errors.sources = "Collection unavailable";
  assert.match(
    render(Overview, { state, onSelect() {} }),
    /role="alert"><strong>sources<\/strong> Collection unavailable/,
  );
  const props = {
    state,
    location: { section: "overview" },
    onSelect() {},
    onToggle() {},
    onToggleSource() {},
    onReveal() {},
    busy: false,
  };
  const sidebar = render(Sidebar, props);
  for (const label of ["添加来源", "新建任务"])
    assert.equal(sidebar.split(`aria-label="${label}"`).length - 1, 1, label);
  assert.match(sidebar, /aria-expanded="false"[^>]*>.*?数据源/);
  assert.match(sidebar, /aria-expanded="true"[^>]*>.*?Proactive Runtime/);
  const selected = render(Sidebar, {
    ...props,
    location: {
      section: "source",
      sourceId: state.proactive!.overview!.sources[0].source_id,
    },
  });
  assert.match(selected, /aria-expanded="true"[^>]*>.*?数据源/);
  assert.match(selected, /aria-current="page" title="屏幕截图"/);
  const editor = render(SourceEditor, {
    state,
    source: state.proactive!.overview!.sources[0],
    agents: state.agents,
    onSave() {},
    onTask() {},
    onCreateTime() {},
  });
  assert.match(editor, /连接 Proactive Runtime/);
  assert.doesNotMatch(
    editor,
    />科技新闻<\/label>/,
    "time-only runtimes are not offered as event recipients",
  );
  assert.equal(
    runtimePhase(
      { ...state.proactive!.overview!.agents[0], enabled: false },
      (key: string) => key,
    ),
    "taskPausedStatus",
  );
});
