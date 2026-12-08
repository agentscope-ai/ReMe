import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import type { ConnectorView, OverviewAgent } from "../../../client/src/wire.ts";
import { sourceState } from "./topology.ts";
import "./status.css";

type T = ReturnType<typeof translator>;
export function runtimePhase(agent: OverviewAgent, t: T): string {
  if (agent.waiting_reason === "completed") return t("taskCompleted");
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
    waiting_batch: "flowWaitBatch",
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
