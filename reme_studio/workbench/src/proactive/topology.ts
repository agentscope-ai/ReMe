import type {
  ProactiveOverview,
  OverviewTransition,
} from "../../../client/src/wire.ts";
import { localRecipients } from "./outputs.ts";

export type Connection = {
  id: string;
  from: string;
  to: string;
  kind: "source" | "claim" | "output" | "delivery" | "process" | "reminder";
  enabled: boolean;
  time: boolean;
  sourceId?: string;
  agentName?: string;
};

export const port = (kind: string, name = "Remy") =>
  JSON.stringify([kind, name]);

/** Connections reflect configured recipients, including paused subscriptions. */
export function connections(overview: ProactiveOverview): Connection[] {
  const agents = overview.agents.filter((agent) => agent.agent_type !== "chat");
  const result: Connection[] = [];
  const add = (value: Omit<Connection, "id">) =>
    result.push({ ...value, id: JSON.stringify([value.from, value.to]) });
  for (const source of overview.sources) {
    for (const name of localRecipients(source)) {
      const agent = agents.find((item) => item.agent_name === name);
      if (!agent) continue;
      add({
        from: port("source", source.source_id),
        to: port("inbox", name),
        kind: "source",
        enabled:
          source.enabled === true && source.available === true && agent.enabled,
        time: source.trigger_type === "time",
        sourceId: source.source_id,
        agentName: name,
      });
    }
  }
  for (const agent of agents) {
    const common = {
      enabled: agent.enabled,
      time: agent.agent_type !== "event",
      agentName: agent.agent_name,
    };
    add({
      ...common,
      from: port("inbox-out", agent.agent_name),
      to: port("agent-in", agent.agent_name),
      kind: "claim",
    });
    add({
      ...common,
      from: port("agent-out", agent.agent_name),
      to: port("outbox-in", agent.agent_name),
      kind: "output",
    });
    add({
      ...common,
      from: port("outbox", agent.agent_name),
      to: port("remy-inbox"),
      kind: "delivery",
    });
  }
  if (
    agents.length ||
    overview.agents.some((agent) => agent.agent_type === "chat")
  ) {
    add({
      from: port("remy-inbox-out"),
      to: port("remy-agent-in"),
      kind: "process",
      enabled: true,
      time: false,
    });
    add({
      from: port("remy-agent-out"),
      to: port("reminders-in"),
      kind: "reminder",
      enabled: true,
      time: false,
    });
  }
  return result;
}

/** Animate only the route confirmed by this event, never sibling subscriptions. */
export function transitionConnections(
  action: OverviewTransition,
  routes: Connection[],
): Connection[] {
  return routes.filter((route) => {
    switch (action.type) {
      case "event_admitted":
        return (
          route.kind === "source" &&
          route.sourceId === action.source_id &&
          route.agentName === action.agent_name
        );
      case "input_claimed":
        return action.agent_name === "Remy"
          ? route.kind === "process"
          : route.kind === "claim" && route.agentName === action.agent_name;
      case "notification_prepared":
        return route.kind === "output" && route.agentName === action.agent_name;
      case "notification_delivered":
        return (
          route.kind === "delivery" &&
          route.agentName === action.agent_name &&
          action.target_agent === "Remy"
        );
      case "reminder_sent":
        return route.kind === "reminder";
      default:
        return false;
    }
  });
}

/** Illustrate one configured, enabled path without inventing a business event. */
export function illustrativeConnections(
  routes: Connection[],
  index: number,
): Connection[] {
  const sources = routes.filter(
    (route) => route.kind === "source" && route.enabled,
  );
  if (!sources.length) return [];
  const source = sources[index % sources.length];
  if (!source) return [];
  return routes.filter(
    (route) =>
      route.enabled &&
      (route.id === source.id ||
        (["claim", "output", "delivery"].includes(route.kind) &&
          route.agentName === source.agentName) ||
        ["process", "reminder"].includes(route.kind)),
  );
}

export function sourceState(source: ProactiveOverview["sources"][number]) {
  if (source.enabled === false) return "paused";
  if (source.available === false) return "unavailable";
  if (
    source.last_error ||
    (source.enabled === true && source.connected === false)
  )
    return "error";
  return source.enabled === true && source.available === true
    ? "enabled"
    : "unknown";
}
