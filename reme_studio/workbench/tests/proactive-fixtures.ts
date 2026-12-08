import { agent, clientInfo } from "../../client/tests/fixtures.ts";
import { defaultSettings } from "../../client/src/settings.ts";
import type { StudioState } from "../../client/src/protocol.ts";
import type {
  ConnectorView,
  OverviewAgent,
  ProactiveOverview,
} from "../../client/src/wire.ts";

export function overviewFixture(): ProactiveOverview {
  const names = ["auto_memory", "notebook_follow_up", "auto_fin", "tech_news"];
  const agents: OverviewAgent[] = names.map((name, index) => ({
    ...agent(name),
    agent_type: index === 3 ? "time" : "event",
    enabled: index !== 1,
    status: index === 2 ? "active" : "idle",
    schedule: index === 3 ? "0 9 * * *" : null,
    pending_events: [3, 8, 12, 0][index],
    in_flight_events: index === 2 ? 2 : 0,
    active_run:
      index === 2
        ? {
            run_id: "run-fin",
            phase: "working",
            tool: "web_search",
            event_ids: ["quote"],
            source_refs: [],
            started_at: "2026-11-30T06:16:05Z",
            completed_at: null,
            session_id: "session-fin",
            turn_id: "turn-fin",
            record_paths: [],
            notification_requested: null,
            error: null,
          }
        : null,
    last_run: null,
    deliveries: [],
    pending_delivery_count: index === 2 ? 1 : 0,
    delivered_count: 5,
  }));
  agents.push({
    ...agent(),
    active_run: null,
    last_run: null,
    deliveries: [],
    pending_delivery_count: 0,
    delivered_count: 0,
  });
  const inputs: [string, string, string[]][] = [
    ["screen_capture_cron", "屏幕截图", [names[0]]],
    ["codex_dialogue_cron", "Codex 对话", [names[0], names[1]]],
    ["claude_code_dialogue_cron", "Claude Code 对话", [names[0], names[1]]],
    ["finance_news_cron", "财经新闻", [names[2]]],
    ["gold_quotes_cron", "黄金行情", [names[2]]],
    ["oil_quotes_cron", "原油行情", [names[2]]],
    ["nasdaq_quotes_cron", "纳斯达克指数", [names[2]]],
    ["btc_quotes_cron", "比特币行情", [names[2]]],
    ["custom", "项目动态", [names[0], names[1]]],
  ];
  const sources: ConnectorView[] = inputs.map(
    ([id, name, runtime_names], index) => ({
      source_id: `preset:${id}`,
      name,
      outputs: [
        {
          source: id,
          kind: "resource",
          runtime_names,
          remote_client: null,
          last_collected_at: null,
          pending_delivery_count: null,
          last_error: null,
        },
      ],
      trigger_type: "event",
      enabled: index !== 2,
      available: true,
      last_event_id: null,
      connected: null,
      binding: null,
      schedule: "*/5 * * * *",
      next_trigger_at: null,
      last_collected_at: "2026-11-30T06:16:05Z",
      last_admitted_at: "2026-11-30T06:16:05Z",
      pending_delivery_count: 0,
      last_error: null,
    }),
  );
  const queues = Object.fromEntries(
    agents
      .filter((item) => item.agent_type !== "chat")
      .map((item) => [
        item.agent_name,
        {
          waiting_count: item.pending_events,
          processing_count: item.in_flight_events,
          processed_count: 10,
        },
      ]),
  );
  return {
    sources,
    agents,
    event_inbox: {
      waiting_count: 23,
      processing_count: 2,
      processed_count: 40,
      queues,
      items: [],
    },
    remy_inbox: {
      priority_counts: { P0: 1, P1: 0, P2: 1 },
      waiting_count: 2,
      processing_count: 0,
      processed_count: 5,
      queues: {},
      items: [],
    },
    reminders: [
      {
        id: "reminder-fin",
        session_id: "session",
        summary: "你关注的黄金价格出现明显波动，已整理相关行情和最新消息。",
        delivered_at: "2026-11-30T06:16:05Z",
        status: "sent",
        notification_ids: [],
        source_refs: [],
        event_ids: [],
        run_ids: [],
        record_paths: [],
      },
    ],
    workspace: [],
    errors: {},
  };
}

export function proactiveState(): StudioState {
  const overview = overviewFixture();
  return {
    revision: 1,
    selectedAgentName: "Remy",
    connection: "connected",
    connectionError: "",
    settings: { ...defaultSettings, language: "zh", theme: "light" },
    clientInfo: {
      ...clientInfo,
      jobs: [...clientInfo.jobs, "watch_proactive_overview"],
    },
    sessionId: "session",
    status: null,
    messages: [],
    reminders: [],
    pending: null,
    surface: null,
    unread: 0,
    readMessageIds: [],
    activePage: "tasks",
    documentTarget: null,
    chatVisible: true,
    chatFocused: false,
    systemNotificationStatus: "unavailable",
    focusTarget: null,
    focusRequest: 0,
    behavior: { animation: { id: 0, clip: "idle", mode: "hold" }, label: "" },
    speech: {
      asr: false,
      tts: false,
      ready: false,
      capture: null,
      playback: null,
      error: null,
    },
    agents: overview.agents,
    proactive: {
      overview,
      sequence: 1,
      live: true,
      asOf: "2026-11-30T06:16:05Z",
      actions: [],
      error: null,
    },
  };
}
