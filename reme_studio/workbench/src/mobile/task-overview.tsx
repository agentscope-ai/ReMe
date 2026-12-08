import { ChevronRight, Plus } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import { sourceIcon, sourceLabel } from "../proactive/flow.ts";
import { runtimePhase, SourceStatus } from "../proactive/status.tsx";
import { runtimeLabel } from "../tasks/runtime-label.ts";
import { formatDate } from "../resources.ts";
import type { TaskLocation } from "../tasks/location.ts";

export default function MobileTaskOverview({
  state,
  onSelect,
}: {
  state: StudioState;
  onSelect: (location: TaskLocation) => void;
}) {
  const language = state.settings.language;
  const t = translator(language);
  const { overview, live } = state.proactive ?? {};
  const canManage = live && state.clientInfo?.jobs.includes("manage_connector");
  const agents =
    overview?.agents.filter((agent) => agent.agent_type !== "chat") ?? [];
  return (
    <div className="mobile-task-directory mobile-task-overview">
      <p
        className="mobile-task-live"
        data-live={live || undefined}
        role="status"
      >
        {t(
          live
            ? "flowLive"
            : overview
              ? "flowOffline"
              : state.clientInfo?.jobs.includes("watch_proactive_overview")
                ? "flowConnecting"
                : "flowUnavailable",
        )}
      </p>
      {Object.entries(overview?.errors ?? {}).map(([key, error]) => (
        <p key={key} className="action-error" role="alert">
          {error}
        </p>
      ))}
      <section>
        <header>
          <h2>{t("flowSources")}</h2>
          <button
            type="button"
            className="icon-button"
            aria-label={t("flowAddSource")}
            disabled={!canManage}
            onClick={() => onSelect({ section: "source-create" })}
          >
            <Plus size={20} aria-hidden />
          </button>
        </header>
        <div className="mobile-settings-links">
          {overview?.sources.map((source) => {
            const Icon = sourceIcon(source);
            return (
              <button
                key={source.source_id}
                type="button"
                className="mobile-setting-link"
                onClick={() =>
                  onSelect({ section: "source", sourceId: source.source_id })
                }
              >
                <Icon size={20} aria-hidden />
                <span>
                  {sourceLabel(source, language)}
                  <SourceStatus source={source} language={language} />
                </span>
                <ChevronRight size={16} aria-hidden />
              </button>
            );
          })}
          {!overview?.sources.length && (
            <p className="mobile-task-empty">{t("flowNoSources")}</p>
          )}
        </div>
      </section>
      <section>
        <h2>Proactive Runtime</h2>
        <div className="mobile-settings-links">
          {agents.map((agent) => (
            <button
              key={agent.agent_name}
              type="button"
              className="mobile-setting-link"
              onClick={() =>
                onSelect({ section: "chat", agentName: agent.agent_name })
              }
            >
              <span>
                {runtimeLabel(agent.agent_name, t)}
                {live && <small>{runtimePhase(agent, t)}</small>}
                {agent.agent_type === "interval" && agent.next_trigger_at && (
                  <small>
                    {t("flowNextAt")}{" "}
                    {formatDate(agent.next_trigger_at, language)}
                  </small>
                )}
              </span>
              <ChevronRight size={16} aria-hidden />
            </button>
          ))}
          {!agents.length && (
            <p className="mobile-task-empty">{t("noAgents")}</p>
          )}
        </div>
      </section>
    </div>
  );
}
