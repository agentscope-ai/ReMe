import { useEffect, useId, useState, type ReactNode } from "react";
import {
  ChevronRight,
  Bell,
  Radio,
  Bot,
  FileText,
  FolderOpen,
  Inbox,
  MessageCircle,
  Pause,
  Play,
  Plus,
  Send,
  SlidersHorizontal,
  Workflow,
} from "lucide-react";
import type { AgentView, StudioState } from "../../../client/src/protocol.ts";
import { translator } from "../../../client/src/i18n.ts";
import { AgentStatus } from "../agent-sidebar.tsx";
import { SidebarHeading } from "../split-pane.tsx";
import { Switch } from "../ui.tsx";
import type { ConnectorView } from "../../../client/src/wire.ts";
import { sourceIcon, sourceLabel } from "../proactive/flow.ts";
import { sourceState } from "../proactive/topology.ts";

export const taskSections = [
  ["chat", "progressTab", MessageCircle],
  ["document", "taskFileTab", FileText],
  ["inbox", "inbox", Inbox],
  ["outbox", "outbox", Send],
  ["manage", "settings", SlidersHorizontal],
] as const;
export type TaskSection = (typeof taskSections)[number][0];
export const taskDirectory = { section: "directory" } as const;
export type TaskLocation =
  | typeof taskDirectory
  | {
      section: "overview" | "source-create" | "remy-inbox" | "reminders";
    }
  | { section: "create"; trigger?: "event" | "time" }
  | { section: "source"; sourceId: string }
  | { section: TaskSection; agentName: string };

function TaskPanel({
  id,
  expanded,
  children,
}: {
  id: string;
  expanded: boolean;
  children: ReactNode;
}) {
  return (
    <div
      id={id}
      className="task-pages-panel"
      data-expanded={expanded}
      aria-hidden={!expanded}
      inert={!expanded}
    >
      <div className="task-pages-content">{children}</div>
    </div>
  );
}

export default function TaskSidebar({
  state,
  location,
  onSelect,
  onToggle,
  onReveal,
  onToggleSource,
  mobile = false,
  busy,
}: {
  state: StudioState;
  location: TaskLocation;
  onSelect: (location: TaskLocation) => void;
  onToggle: (agent: AgentView) => void;
  onReveal: (name: string) => void;
  onToggleSource: (source: ConnectorView) => void;
  busy: boolean;
  mobile?: boolean;
}) {
  const t = translator(state.settings.language);
  const tasks =
    state.agents?.filter((agent) => agent.agent_type !== "chat") ?? [];
  const id = useId();
  const selectedName = "agentName" in location ? location.agentName : undefined;
  const [collapsedTask, setCollapsedTask] = useState<string | null>(null);
  const sources = state.proactive?.overview?.sources ?? [];
  const sourceId =
    location.section === "source" ? location.sourceId : undefined;
  const [sourcesExpanded, setSourcesExpanded] = useState(Boolean(sourceId));
  const [runtimesExpanded, setRuntimesExpanded] = useState(!mobile);
  useEffect(() => {
    if (sourceId || location.section === "source-create")
      setSourcesExpanded(true);
  }, [sourceId, location.section]);
  useEffect(() => {
    if (selectedName) setRuntimesExpanded(true);
  }, [selectedName]);
  const manageTasks = state.clientInfo?.jobs.includes(
    "manage_proactive_runtime",
  );
  const manageSources = state.clientInfo?.jobs.includes("manage_connector");
  const toggle = (name: string) => {
    if (name === selectedName) {
      setCollapsedTask((current) => (current === name ? null : name));
    } else {
      setCollapsedTask(null);
      onSelect({ agentName: name, section: "chat" });
    }
  };
  return (
    <nav
      className="agent-sidebar task-sidebar"
      aria-label={t("proactiveIntelligence")}
    >
      {!mobile && (
        <SidebarHeading title={t("proactiveIntelligence")}>
          <button
            type="button"
            className="icon-button"
            aria-label={t("taskCreate")}
            title={t("taskCreate")}
            disabled={busy || !manageTasks}
            onClick={() => onSelect({ section: "create" })}
          >
            <Plus size={16} aria-hidden />
          </button>
        </SidebarHeading>
      )}
      <div className="task-overview-link">
        <button
          type="button"
          className="agent-row"
          aria-current={location.section === "overview" ? "page" : undefined}
          onClick={() => onSelect({ section: "overview" })}
        >
          <Workflow size={16} aria-hidden />
          {t("proactiveOverview")}
        </button>
      </div>
      <div className="agent-navigation">
        <div className="task-category-heading">
          <button
            type="button"
            aria-expanded={sourcesExpanded}
            aria-controls={`${id}-sources`}
            onClick={() => setSourcesExpanded((value) => !value)}
          >
            <Radio size={16} aria-hidden />
            <span>{t("flowSources")}</span>
            <small>{sources.length}</small>
            <ChevronRight
              className="task-category-chevron"
              size={12}
              aria-hidden
            />
          </button>
          <button
            type="button"
            className="icon-button"
            disabled={busy || !manageSources}
            aria-label={t("flowAddSource")}
            onClick={() => onSelect({ section: "source-create" })}
          >
            <Plus size={13} />
          </button>
        </div>
        <TaskPanel id={`${id}-sources`} expanded={sourcesExpanded}>
          <div className="task-category-content">
            <ul className="agent-list" aria-label={t("flowSources")}>
              {sources.map((source) => {
                const Icon = sourceIcon(source);
                return (
                  <li
                    key={source.source_id}
                    className="task-source-row"
                    data-disabled={source.enabled === false || undefined}
                  >
                    <button
                      type="button"
                      className="agent-row"
                      aria-current={
                        sourceId === source.source_id ? "page" : undefined
                      }
                      title={sourceLabel(source, state.settings.language)}
                      onClick={() =>
                        onSelect({
                          section: "source",
                          sourceId: source.source_id,
                        })
                      }
                    >
                      <Icon size={15} />
                      <span className="agent-name">
                        {sourceLabel(source, state.settings.language)}
                      </span>
                      <i
                        className="task-source-status"
                        data-status={sourceState(source)}
                      />
                    </button>
                    {source.trigger_type !== "time" && (
                      <button
                        type="button"
                        className="task-source-toggle"
                        disabled={
                          busy ||
                          !manageSources ||
                          !state.proactive?.live ||
                          source.available !== true
                        }
                        aria-label={`${t(source.enabled ? "taskPause" : "taskEnable")} ${sourceLabel(source, state.settings.language)}`}
                        title={t(source.enabled ? "taskPause" : "taskEnable")}
                        onClick={() => onToggleSource(source)}
                      >
                        {source.enabled ? (
                          <Pause size={12} />
                        ) : (
                          <Play size={12} />
                        )}
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
            {!sources.length && (
              <p className="agent-list-empty">{t("flowNoSources")}</p>
            )}
          </div>
        </TaskPanel>
        <div className="task-category-heading">
          <button
            type="button"
            aria-expanded={runtimesExpanded}
            aria-controls={`${id}-runtimes`}
            onClick={() => setRuntimesExpanded((value) => !value)}
          >
            <Bot size={16} aria-hidden />
            <span>Proactive Runtime</span>
            <small>{tasks.length}</small>
            <ChevronRight
              className="task-category-chevron"
              size={12}
              aria-hidden
            />
          </button>
          <button
            type="button"
            className="icon-button"
            disabled={busy || !manageTasks}
            aria-label={t("taskCreate")}
            onClick={() => onSelect({ section: "create" })}
          >
            <Plus size={13} />
          </button>
        </div>
        <TaskPanel id={`${id}-runtimes`} expanded={runtimesExpanded}>
          <div className="task-category-content">
            {tasks.length ? (
              <ul className="agent-list" aria-label="Proactive Runtime">
                {tasks.map((agent) => {
                  const name = agent.agent_name;
                  const selected = selectedName === name;
                  const expanded = selected && collapsedTask !== name;
                  const pagesId = `${id}-${name}`;
                  return (
                    <li
                      key={name}
                      className="agent-row-wrapper"
                      data-disabled={!agent.enabled || undefined}
                      data-expanded={expanded}
                    >
                      <button
                        type="button"
                        className="agent-row"
                        title={name}
                        aria-current={selected || undefined}
                        aria-expanded={mobile ? undefined : expanded}
                        aria-controls={mobile ? undefined : pagesId}
                        onClick={() => toggle(name)}
                        onContextMenu={
                          mobile
                            ? undefined
                            : (event) => {
                                event.preventDefault();
                                event.currentTarget.focus({
                                  preventScroll: true,
                                });
                                toggle(name);
                              }
                        }
                      >
                        <span
                          className="agent-trigger"
                          data-trigger={agent.agent_type}
                        >
                          {agent.agent_type === "time" ? "Time" : "Event"}
                        </span>
                        <span className="agent-name">{name}</span>
                        <AgentStatus agent={agent} t={t} compact />
                        <ChevronRight
                          className="task-expand-indicator"
                          size={14}
                          aria-hidden
                        />
                      </button>
                      {!mobile && (
                        <TaskPanel id={pagesId} expanded={expanded}>
                          <ul
                            className="task-pages"
                            aria-label={t("agentPages", { name })}
                          >
                            {taskSections.map(([section, label, Icon]) => (
                              <li key={section}>
                                <button
                                  type="button"
                                  className="agent-row"
                                  aria-current={
                                    selected && location.section === section
                                      ? "page"
                                      : undefined
                                  }
                                  onClick={() =>
                                    onSelect({ agentName: name, section })
                                  }
                                >
                                  <Icon size={14} aria-hidden />
                                  {t(label)}
                                </button>
                              </li>
                            ))}
                            <li className="task-page-actions">
                              <label
                                className="task-enabled-row"
                                htmlFor={`${pagesId}-enabled`}
                              >
                                {agent.enabled ? (
                                  <Play size={14} aria-hidden />
                                ) : (
                                  <Pause size={14} aria-hidden />
                                )}
                                <span>
                                  {t(
                                    agent.enabled
                                      ? "taskEnabledStatus"
                                      : "taskPausedStatus",
                                  )}
                                </span>
                                <Switch
                                  id={`${pagesId}-enabled`}
                                  checked={agent.enabled}
                                  disabled={busy || !manageTasks}
                                  aria-label={t(
                                    agent.enabled
                                      ? "taskEnabledStatus"
                                      : "taskPausedStatus",
                                  )}
                                  title={t(
                                    agent.enabled ? "taskPause" : "taskEnable",
                                  )}
                                  onCheckedChange={() => onToggle(agent)}
                                />
                              </label>
                            </li>
                            <li>
                              <button
                                type="button"
                                className="agent-row"
                                onClick={() => onReveal(name)}
                              >
                                <FolderOpen size={14} aria-hidden />
                                {t("taskOpenDirectory")}
                              </button>
                            </li>
                          </ul>
                        </TaskPanel>
                      )}
                    </li>
                  );
                })}
              </ul>
            ) : (
              <p className="agent-list-empty" role="status">
                {t("noAgents")}
              </p>
            )}
          </div>
        </TaskPanel>
        <div className="task-delivery-links">
          <button
            type="button"
            className="agent-row"
            aria-current={
              location.section === "remy-inbox" ? "page" : undefined
            }
            onClick={() => onSelect({ section: "remy-inbox" })}
          >
            <Inbox size={15} />
            <span>{t("flowRemyInbox")}</span>
          </button>
          <button
            type="button"
            className="agent-row"
            aria-current={location.section === "reminders" ? "page" : undefined}
            onClick={() => onSelect({ section: "reminders" })}
          >
            <Bell size={15} />
            <span>{t("flowReminders")}</span>
          </button>
        </div>
      </div>
    </nav>
  );
}
