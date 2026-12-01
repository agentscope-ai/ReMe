import { useContext, useEffect, useRef, useState, type ReactNode } from "react";
import {
  ArrowUpRight,
  Bell,
  Bot,
  Clock3,
  Inbox,
  Radio,
  Send,
  Sparkles,
  Workflow,
} from "lucide-react";
import type { StudioState } from "../../../client/src/protocol.ts";
import type { ConnectorView, OverviewAgent } from "../../../client/src/wire.ts";
import { translator } from "../../../client/src/i18n.ts";
import type { TaskLocation } from "../tasks/sidebar.tsx";
import { WorkspaceLayout } from "../workspace-titlebar.tsx";
import { plainText } from "../resources.ts";
import { sourceIcon, sourceLabel } from "./flow.ts";
import {
  connections,
  illustrativeConnections,
  port,
  sourceState,
  transitionConnections,
} from "./topology.ts";
import FlowConnections, { type Pulse } from "./connections.tsx";
import FlowRow, { LayerHeading } from "./row.tsx";
import "./proactive.css";
import "./overview.css";

type T = ReturnType<typeof translator>;
export function runtimePhase(agent: OverviewAgent, t: T): string {
  if (!agent.enabled) return t("taskPausedStatus");
  if (agent.error || agent.status === "error") return t("agentError");
  const phases = {
    thinking: "flowThinking",
    working: "flowWorking",
    remembering: "flowRemembering",
    answering: "flowAnswering",
    committing: "flowCommitting",
    waiting: "flowExecutionWait",
  } as const;
  const current = agent.active_run?.phase;
  if (current && current in phases)
    return t(phases[current as keyof typeof phases]);
  const waiting = {
    cooldown: "flowCooldown",
    retry_backoff: "flowRetry",
    execution_wait: "flowExecutionWait",
    waiting_input: "flowWaitEvent",
    waiting_schedule: "flowWaitTime",
    stopped: "flowInterrupted",
  } as const;
  if (agent.waiting_reason && agent.waiting_reason in waiting)
    return t(waiting[agent.waiting_reason as keyof typeof waiting]);
  return t(agent.status === "active" ? "agentRunning" : "agentIdle");
}

export function SourceStatus({
  source,
  language,
}: {
  source: ConnectorView;
  language: StudioState["settings"]["language"];
}) {
  const t = translator(language);
  const status = sourceState(source);
  const labels = {
    paused: "taskPausedStatus",
    unavailable: "flowUnavailableSource",
    error: "agentError",
    enabled: "taskEnabledStatus",
    unknown: "flowUnknownStatus",
  } as const;
  return (
    <span className="flow-status" data-status={status}>
      <i aria-hidden />
      {t(labels[status])}
    </span>
  );
}

export function FlowPort({
  kind,
  name,
  side,
}: {
  kind: string;
  name?: string;
  side: "top" | "bottom" | "left" | "right";
}) {
  return (
    <i
      className="flow-port"
      data-flow-port={port(kind, name)}
      data-side={side}
      aria-hidden
    />
  );
}

/** Baseline on mount/resume; hidden, stale and historical snapshots never replay transfers. */
function useFlowPlayback(
  state: StudioState,
  routes: ReturnType<typeof connections>,
) {
  const packet = state.proactive;
  const [visible, setVisible] = useState(
    () => typeof document === "undefined" || !document.hidden,
  );
  const [reduced, setReduced] = useState(
    () =>
      typeof matchMedia === "function" &&
      matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  const [pulses, setPulses] = useState<Pulse[]>([]);
  const playback = useRef({
    seen: new Set(packet?.actions.map((action) => action.id)),
    enabled: false,
  });
  const scope = JSON.stringify([
    state.settings.endpoint,
    state.clientInfo?.workspace_dir,
  ]);
  const enabled =
    state.activePage === "tasks" &&
    Boolean(packet?.live) &&
    visible &&
    !reduced;
  const routeKey = JSON.stringify(
    routes.map((route) => [route.id, route.enabled]),
  );
  useEffect(() => {
    const media = matchMedia("(prefers-reduced-motion: reduce)");
    const motion = () => setReduced(media.matches);
    const visibility = () => setVisible(!document.hidden);
    media.addEventListener("change", motion);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      media.removeEventListener("change", motion);
      document.removeEventListener("visibilitychange", visibility);
    };
  }, []);
  useEffect(() => {
    playback.current = {
      seen: new Set(packet?.actions.map((action) => action.id)),
      enabled: false,
    };
    setPulses([]);
  }, [scope]);
  useEffect(() => {
    const recent =
      packet?.actions.filter((action) => {
        if (playback.current.seen.has(action.id)) return false;
        playback.current.seen.add(action.id);
        if (playback.current.seen.size > 256)
          playback.current.seen.delete(
            playback.current.seen.values().next().value!,
          );
        return true;
      }) ?? [];
    const resumed = enabled && !playback.current.enabled;
    playback.current.enabled = enabled;
    if (!enabled || resumed) {
      setPulses([]);
      return;
    }
    const next = recent.flatMap((action, index) =>
      transitionConnections(action, routes).map((route) => ({
        id: `${action.id}:${route.id}`,
        route: route.id,
        delay: Math.min(index * 100, 500),
        expires: Date.now() + 2000 + Math.min(index * 100, 500),
      })),
    );
    if (next.length)
      setPulses((value) =>
        [...value.filter((pulse) => pulse.expires > Date.now()), ...next].slice(
          -24,
        ),
      );
  }, [packet?.sequence, enabled, scope]);
  useEffect(() => {
    if (!enabled) return;
    let sequence = 0;
    const timer = setInterval(() => {
      const now = Date.now();
      const next = illustrativeConnections(routes, sequence++).map(
        (route, index) => ({
          id: `demo:${now}:${route.id}`,
          route: route.id,
          demo: true,
          delay: index * 400,
          expires: now + 2000 + index * 400,
        }),
      );
      setPulses((value) =>
        [...value.filter((pulse) => pulse.expires > now), ...next].slice(-24),
      );
    }, 5000);
    return () => clearInterval(timer);
  }, [enabled, scope, routeKey]);
  useEffect(() => {
    if (!pulses.length) return;
    const timer = setTimeout(
      () =>
        setPulses((value) =>
          value.filter((pulse) => pulse.expires > Date.now()),
        ),
      Math.max(
        0,
        Math.min(...pulses.map((pulse) => pulse.expires)) - Date.now(),
      ) + 10,
    );
    return () => clearTimeout(timer);
  }, [pulses]);
  return { pulses, enabled };
}

export default function ProactiveOverview({
  state,
  onSelect,
}: {
  state: StudioState;
  onSelect: (location: TaskLocation) => void;
}) {
  const t = translator(state.settings.language);
  const mobile = useContext(WorkspaceLayout)?.mobile;
  const overview = state.proactive?.overview;
  const live = Boolean(state.proactive?.live);
  const routes = overview ? connections(overview) : [];
  const { pulses, enabled } = useFlowPlayback(state, routes);
  const [focused, setFocused] = useState<string | null>(null);
  const agents =
    overview?.agents.filter((agent) => agent.agent_type !== "chat") ?? [];
  const remy = overview?.agents.find((agent) => agent.agent_type === "chat");
  const running = live
    ? agents.filter(
        (agent) =>
          agent.enabled && (agent.active_run || agent.status === "active"),
      ).length
    : 0;
  const unavailable =
    state.clientInfo &&
    !state.clientInfo.jobs.includes("watch_proactive_overview");
  const hover = (id: string) => ({
    onMouseEnter: () => setFocused(id),
    onMouseLeave: () => setFocused(null),
    onFocus: () => setFocused(id),
    onBlur: () => setFocused(null),
  });
  const dimmed = (id: string, source: boolean) =>
    focused !== null &&
    focused !== id &&
    !overview?.sources.some((item) =>
      source
        ? item.source_id === id && item.runtime_names.includes(focused)
        : item.source_id === focused && item.runtime_names.includes(id),
    );
  const clock = state.proactive?.asOf
    ? new Date(state.proactive.asOf).toLocaleTimeString(
        state.settings.language === "zh" ? "zh-CN" : "en",
        { hour12: false },
      )
    : null;
  const status = t(
    live ? "flowLive" : overview ? "flowOffline" : "flowConnecting",
  );
  const node = (
    kind: string,
    label: string,
    icon: ReactNode,
    value: ReactNode,
    location: TaskLocation,
    ports: ReactNode,
    detail?: ReactNode,
  ) => (
    <button
      type="button"
      className="flow-mini-node"
      data-kind={kind}
      onClick={() => onSelect(location)}
    >
      {ports}
      {icon}
      <span>{label}</span>
      <strong>{value}</strong>
      {detail}
    </button>
  );
  return (
    <div className="proactive-overview" data-embedded>
      <div className="flow-overview-scroll">
        <header className="flow-hero">
          <div>
            <span className="flow-eyebrow">
              <Workflow size={13} />
              PROACTIVE FLOW
            </span>
            <h1>
              {!mobile && t("proactiveOverview")}
              <span className="flow-live-badge" data-live={live}>
                <i aria-hidden />
                {status}
              </span>
              {enabled && (
                <span className="flow-demo-badge">
                  <i aria-hidden />
                  {t("flowDemoLegend")}
                </span>
              )}
            </h1>
            <p>{t("flowOverviewHint")}</p>
          </div>
          <div className="flow-hero-stats">
            <span>
              <strong>{overview?.sources.length ?? "—"}</strong>
              {t("flowSources")}
            </span>
            <span>
              <strong>{agents.length}</strong>Runtimes
            </span>
            <span data-running={running > 0}>
              <strong>{running}</strong>
              {t("agentRunning")}
            </span>
          </div>
        </header>
        {Object.entries(overview?.errors ?? {}).map(([owner, error]) => (
          <p className="flow-resource-error" role="alert" key={owner}>
            <strong>{owner}</strong> {error}
          </p>
        ))}
        {!overview ? (
          <div className="flow-loading">
            <Radio size={28} />
            <p>{t(unavailable ? "flowUnavailable" : "flowConnecting")}</p>
          </div>
        ) : (
          <>
            <div className="flow-canvas" data-animate={enabled}>
              <FlowConnections
                routes={routes}
                pulses={pulses}
                focused={focused}
              />
              <section
                className="flow-layer"
                data-layer="sources"
                aria-label={t("flowSources")}
              >
                <FlowRow
                  number="01"
                  title={t("flowSources")}
                  caption={t("flowSourceLayerHint")}
                  count={overview.sources.length}
                  className="flow-source-grid"
                  language={state.settings.language}
                >
                  {overview.sources.map((source) => {
                    const Icon = sourceIcon(source);
                    return (
                      <button
                        type="button"
                        key={source.source_id}
                        className="flow-source-card"
                        data-dim={dimmed(source.source_id, true)}
                        data-status={sourceState(source)}
                        {...hover(source.source_id)}
                        onClick={() =>
                          onSelect({
                            section: "source",
                            sourceId: source.source_id,
                          })
                        }
                      >
                        <span className="flow-source-symbol">
                          <Icon size={20} strokeWidth={1.6} />
                        </span>
                        <span className="flow-source-copy">
                          <strong
                            title={sourceLabel(source, state.settings.language)}
                          >
                            {sourceLabel(source, state.settings.language)}
                          </strong>
                          <SourceStatus
                            source={source}
                            language={state.settings.language}
                          />
                        </span>
                        <ArrowUpRight className="flow-card-open" size={14} />
                        <FlowPort
                          kind="source"
                          name={source.source_id}
                          side="bottom"
                        />
                      </button>
                    );
                  })}
                  <button
                    type="button"
                    className="flow-empty-card"
                    aria-label={t("flowAddSource")}
                    disabled={!live}
                    onClick={() => onSelect({ section: "source-create" })}
                  >
                    {!overview.sources.length && t("flowNoSources")}
                    <span>
                      {t("flowAddSource")} <ArrowUpRight size={14} />
                    </span>
                  </button>
                </FlowRow>
              </section>
              <section
                className="flow-layer"
                data-layer="runtimes"
                aria-label="Proactive Runtime"
              >
                <FlowRow
                  number="02"
                  title="Proactive Runtime"
                  caption={t("flowRuntimeLayerHint")}
                  count={agents.length}
                  className="flow-runtime-grid"
                  language={state.settings.language}
                >
                  {agents.map((agent) => {
                    const name = agent.agent_name;
                    const working =
                      live &&
                      agent.enabled &&
                      Boolean(agent.active_run || agent.status === "active");
                    const queue = overview.event_inbox.queues[name];
                    const phase = live
                      ? runtimePhase(agent, t)
                      : t("flowStaleStatus");
                    const tool = live ? agent.active_run?.tool : null;
                    return (
                      <article
                        key={name}
                        className="flow-runtime-card"
                        data-working={working}
                        data-paused={!agent.enabled}
                        data-error={Boolean(
                          live &&
                          agent.enabled &&
                          (agent.error || agent.status === "error"),
                        )}
                        data-dim={dimmed(name, false)}
                        {...hover(name)}
                      >
                        <FlowPort kind="inbox" name={name} side="top" />
                        <FlowPort kind="outbox" name={name} side="bottom" />
                        <button
                          type="button"
                          className="flow-runtime-title"
                          onClick={() =>
                            onSelect({ agentName: name, section: "chat" })
                          }
                        >
                          <span className="flow-runtime-symbol">
                            <Bot size={18} />
                          </span>
                          <span>
                            <strong title={name}>{name}</strong>
                            <small>{phase}</small>
                          </span>
                          <ArrowUpRight size={14} />
                        </button>
                        <div className="flow-runtime-pipeline">
                          {node(
                            "inbox",
                            t("inbox"),
                            <Inbox size={17} />,
                            queue?.waiting_count ?? agent.pending_events,
                            { agentName: name, section: "inbox" },
                            <>
                              <FlowPort
                                kind="inbox-out"
                                name={name}
                                side="right"
                              />
                            </>,
                          )}
                          {node(
                            "agent",
                            "Agent",
                            <span className="flow-agent-core">
                              <Sparkles size={19} />
                            </span>,
                            !live
                              ? t("flowStaleStatus")
                              : working
                                ? t("agentRunning")
                                : t(
                                    agent.enabled
                                      ? "agentIdle"
                                      : "taskPausedStatus",
                                  ),
                            { agentName: name, section: "chat" },
                            <>
                              <FlowPort
                                kind="agent-in"
                                name={name}
                                side="left"
                              />
                              <FlowPort
                                kind="agent-out"
                                name={name}
                                side="right"
                              />
                            </>,
                          )}
                          {node(
                            "outbox",
                            t("outbox"),
                            <Send size={17} />,
                            agent.pending_delivery_count,
                            { agentName: name, section: "outbox" },
                            <>
                              <FlowPort
                                kind="outbox-in"
                                name={name}
                                side="left"
                              />
                            </>,
                          )}
                        </div>
                        {(tool || agent.schedule) && (
                          <div className="flow-runtime-foot">
                            {tool && (
                              <span title={tool}>
                                <i data-working={working} />
                                {tool}
                              </span>
                            )}
                            {agent.schedule && (
                              <span title={agent.schedule}>
                                <Clock3 size={11} />
                                {t("taskTimeTrigger")}
                              </span>
                            )}
                          </div>
                        )}
                      </article>
                    );
                  })}
                  {!agents.length && (
                    <button
                      type="button"
                      className="flow-empty-card"
                      onClick={() => onSelect({ section: "create" })}
                    >
                      {t("noAgents")}
                      <span>
                        {t("taskCreate")} <ArrowUpRight size={14} />
                      </span>
                    </button>
                  )}
                </FlowRow>
              </section>
              <section
                className="flow-layer"
                data-layer="remy"
                aria-label={t("flowDeliveryLayer")}
              >
                <LayerHeading
                  number="03"
                  title={t("flowDeliveryLayer")}
                  caption={t("flowRemyHint")}
                />
                <div
                  className="flow-remy-hub"
                  data-working={live && remy?.status === "active"}
                >
                  {node(
                    "remy-inbox",
                    t("flowRemyInbox"),
                    <Inbox size={21} />,
                    <>
                      {overview.remy_inbox.waiting_count}
                      <small>{t("flowPending")}</small>
                    </>,
                    { section: "remy-inbox" },
                    <>
                      <FlowPort kind="remy-inbox" side="top" />
                      <FlowPort kind="remy-inbox-out" side="right" />
                    </>,
                    <span
                      className="flow-priority-counts"
                      title={t("flowPriorityCounts")}
                    >
                      {(["P0", "P1", "P2"] as const).map((priority) => (
                        <span key={priority} data-priority={priority}>
                          {priority}
                          <b>
                            {overview.remy_inbox.priority_counts?.[priority] ??
                              "—"}
                          </b>
                        </span>
                      ))}
                    </span>,
                  )}
                  <div className="flow-remy-agent">
                    <FlowPort kind="remy-agent-in" side="left" />
                    <div className="flow-remy-orbit">
                      <Sparkles size={26} />
                    </div>
                    <strong>Remy</strong>
                    <span>
                      {t(
                        live && remy?.status === "active"
                          ? "flowThinking"
                          : "flowRemyDecision",
                      )}
                    </span>
                    <FlowPort kind="remy-agent-out" side="right" />
                  </div>
                  <button
                    type="button"
                    className="flow-reminder-node"
                    onClick={() => onSelect({ section: "reminders" })}
                  >
                    <FlowPort kind="reminders-in" side="left" />
                    <div>
                      <Bell size={19} />
                      <strong>{t("flowReminders")}</strong>
                      <span>{overview.reminders.length}</span>
                      <ArrowUpRight size={14} />
                    </div>
                    <p>
                      {overview.reminders[0]
                        ? plainText(overview.reminders[0].summary)
                        : t("flowNoReminders")}
                    </p>
                    <small>{t("flowRemindersHint")}</small>
                  </button>
                </div>
              </section>
            </div>
            <footer className="flow-overview-footer">
              <span>
                <i />
                {t("flowConnectionLegend")}
                <i data-pulse />
                {t("flowPulseLegend")}
              </span>
              {clock && <time>{t("flowUpdated", { time: clock })}</time>}
            </footer>
          </>
        )}
      </div>
    </div>
  );
}
