import { useCallback, useContext, useEffect, useRef, useState } from "react";
import { ArrowUpRight, Plus, RefreshCw } from "lucide-react";
import type { AgentView, StudioState } from "../../../client/src/protocol.ts";
import { errorText, translator } from "../../../client/src/i18n.ts";
import AgentResources from "../agent-resources.tsx";
import Chat from "../chat/index.tsx";
import { useHost } from "../host.ts";
import {
  useNavigation,
  useNavigationBlocker,
  useNavigationState,
} from "../navigation.tsx";
import ProactiveOverview from "../proactive/index.tsx";
import SourcePage from "../proactive/sources.tsx";
import Reminders from "../reminders.tsx";
import type { ConnectorView } from "../../../client/src/wire.ts";
import { useResource } from "../resources.ts";
import SplitPane from "../split-pane.tsx";
import MobileMenu from "../mobile/menu.tsx";
import { WorkspaceLayout } from "../workspace-titlebar.tsx";
import TaskEditor from "./editor.tsx";
import TaskDocument from "./document.tsx";
import TaskSidebar, {
  taskDirectory,
  taskSections,
  type TaskLocation,
} from "./sidebar.tsx";
import "./workspace.css";

export default function Tasks({
  state,
  collapsed,
  onNavigate,
}: {
  state: StudioState;
  collapsed?: boolean;
  onNavigate: () => void;
}) {
  const { action } = useHost();
  const mobile = useContext(WorkspaceLayout)?.mobile;
  const request = useResource();
  const t = translator(state.settings.language);
  const active = state.activePage === "tasks";
  const [location, setLocation] = useNavigationState<
    TaskLocation & { viaOverview?: true }
  >("tasks", "location", mobile ? taskDirectory : { section: "overview" });
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [revision, setRevision] = useState(0);
  const [editing, setEditing] = useState(false);
  const [navigationBlocked, setNavigationBlocked] = useState(false);
  const sourceEditing = useCallback((value: boolean) => {
    setEditing(value);
    if (!value) setNavigationBlocked(false);
  }, []);
  useNavigationBlocker("tasks", active && editing);
  const name = "agentName" in location ? location.agentName : undefined;
  const agent = state.agents?.find((item) => item.agent_name === name);
  const { section } = location;
  const updateLocation = useNavigation()?.update;
  const focus = useRef(0);
  const pendingFocus = Boolean(
    state.focusRequest &&
    state.focusRequest !== focus.current &&
    state.focusTarget,
  );
  useEffect(() => {
    if (!active || pendingFocus || editing) return;
    const selected = section === "chat" ? agent?.agent_name : undefined;
    if ((selected ?? "Remy") === state.selectedAgentName) return;
    void action({ type: "agent.select", agentName: selected ?? null }).catch(
      setError,
    );
  }, [
    active,
    pendingFocus,
    editing,
    section,
    agent?.agent_name,
    state.selectedAgentName,
  ]);
  useEffect(() => {
    if (
      !active ||
      !state.focusRequest ||
      focus.current === state.focusRequest ||
      !state.focusTarget
    )
      return;
    if (editing) {
      setNavigationBlocked(true);
      return;
    }
    focus.current = state.focusRequest;
    const agentName = state.selectedAgentName;
    if (!agentName || agentName === "Remy") return;
    const target = state.focusTarget;
    if (target.kind === "mail") {
      if (target.agentName !== agentName) return;
      updateLocation?.(
        "tasks",
        `${agentName}:outbox:selected`,
        "",
        () => target.id,
      );
    }
    setLocation({
      agentName,
      section: target.kind === "mail" ? "outbox" : "chat",
    });
  }, [
    active,
    editing,
    state.focusRequest,
    state.focusTarget,
    state.selectedAgentName,
    updateLocation,
  ]);
  const select = (value: TaskLocation) => {
    if (editing) {
      setNavigationBlocked(true);
      return;
    }
    setError(null);
    const viaOverview =
      mobile &&
      value.section !== "directory" &&
      value.section !== "overview" &&
      (section === "overview" || location.viaOverview);
    setLocation(viaOverview ? { ...value, viaOverview: true } : value);
    onNavigate();
  };
  const manage = async (operation: () => Promise<unknown>) => {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      await operation();
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  };
  const toggle = (value: AgentView) =>
    void manage(() =>
      request({
        type: "task",
        action: "update",
        agent_name: value.agent_name,
        settings: { enabled: !value.enabled },
      }),
    );
  const sourceId =
    location.section === "source" ? location.sourceId : undefined;
  const source = state.proactive?.overview?.sources.find(
    (value) => value.source_id === sourceId,
  );
  const toggleSource = (value: ConnectorView) =>
    void manage(() =>
      request({
        type: "connector",
        action: "update",
        source_id: value.source_id,
        enabled: !value.enabled,
      }),
    );
  const sectionLabel =
    section === "directory"
      ? "proactiveIntelligence"
      : section === "overview"
        ? "proactiveOverview"
        : section === "create"
          ? "taskCreate"
          : section === "source-create"
            ? "flowAddSource"
            : section === "source"
              ? "flowSourceSettings"
              : section === "remy-inbox"
                ? "flowRemyInbox"
                : section === "reminders"
                  ? "flowReminders"
                  : taskSections.find(([id]) => id === section)![1];
  const path = [
    {
      label: t("proactiveIntelligence"),
      revealSidebar: true,
      onSelect: () => select({ section: "overview" }),
    },
    ...(name
      ? [
          {
            label: name,
            title: name,
            onSelect: () => select({ agentName: name, section: "chat" }),
          },
        ]
      : []),
    { label: source?.name ?? t(sectionLabel) },
  ];
  const jobs = state.clientInfo?.jobs;
  return (
    <SplitPane
      name="tasks"
      contentKey={JSON.stringify([location, editing])}
      language={state.settings.language}
      collapsed={collapsed}
      path={path}
      mobileView={section === "directory" ? "navigation" : "content"}
      keepMobileSidebar
      mobileTitle={
        name ??
        (section === "overview" ||
        section === "create" ||
        section === "remy-inbox" ||
        section === "reminders"
          ? t(sectionLabel)
          : undefined)
      }
      mobileNavigation={
        name ? (
          <MobileMenu
            label={name}
            value={section}
            disabled={editing}
            items={taskSections.map(([value, key]) => ({
              value,
              label: t(key),
            }))}
            onSelect={(section) =>
              select({
                agentName: name,
                section: section as (typeof taskSections)[number][0],
              })
            }
          />
        ) : undefined
      }
      actions={
        <>
          {mobile &&
            section === "overview" &&
            state.agents?.some((item) => item.agent_type !== "chat") && (
              <button
                type="button"
                className="titlebar-button"
                aria-label={t("taskCreate")}
                disabled={
                  !jobs?.includes("manage_proactive_runtime") || busy || editing
                }
                onClick={() => select({ section: "create" })}
              >
                <Plus size={22} aria-hidden />
              </button>
            )}
          {section === "document" && agent?.task_path && (
            <button
              type="button"
              className="titlebar-button"
              aria-label={t("openInKnowledge")}
              title={t("openInKnowledge")}
              disabled={!jobs?.includes("load_file") || editing}
              onClick={() =>
                void action({
                  type: "document.open",
                  path: agent.task_path!,
                }).catch(setError)
              }
            >
              <ArrowUpRight size={16} aria-hidden />
            </button>
          )}
          {(section === "inbox" || section === "outbox") && (
            <button
              type="button"
              className="titlebar-button"
              aria-label={t(
                section === "inbox" ? "refreshInbox" : "refreshOutbox",
              )}
              title={t(section === "inbox" ? "refreshInbox" : "refreshOutbox")}
              disabled={
                !jobs?.includes(
                  section === "inbox"
                    ? "list_agent_inbox"
                    : "list_task_reminders",
                )
              }
              onClick={() => setRevision((value) => value + 1)}
            >
              <RefreshCw size={16} aria-hidden />
            </button>
          )}
        </>
      }
      sidebar={
        <TaskSidebar
          mobile={mobile}
          state={state}
          location={mobile ? taskDirectory : location}
          onSelect={select}
          onToggle={toggle}
          onToggleSource={toggleSource}
          onReveal={(agentName) =>
            void manage(() => action({ type: "agent.reveal", agentName }))
          }
          busy={busy}
        />
      }
    >
      <section className="agent-workspace tasks-workspace">
        {error != null && (
          <p className="action-error" role="alert">
            {errorText(error, state.settings.language)}
          </p>
        )}
        {section === "directory" ? null : section === "overview" ? (
          <ProactiveOverview state={state} onSelect={select} />
        ) : section === "source" || section === "source-create" ? (
          <SourcePage
            key={sourceId ?? "new"}
            state={state}
            sourceId={sourceId}
            onSelect={select}
            onEditingChange={sourceEditing}
            navigationBlocked={navigationBlocked}
            onSaved={(id) => {
              setEditing(false);
              setNavigationBlocked(false);
              if (!sourceId) {
                setLocation({ ...location, section: "source", sourceId: id });
                onNavigate();
              }
            }}
          />
        ) : section === "remy-inbox" ? (
          <AgentResources
            state={state}
            agentName="Remy"
            inbox
            active={active}
            embedded
          />
        ) : section === "reminders" ? (
          <Reminders state={state} page="tasks" />
        ) : section === "create" ? (
          <section className="agent-resource-page" aria-label={t("taskCreate")}>
            <TaskEditor
              state={state}
              initialTrigger={
                location.section === "create" ? location.trigger : undefined
              }
              onCreated={(agentName) => select({ agentName, section: "chat" })}
            />
          </section>
        ) : agent ? (
          <div className="agent-content" key={agent.agent_name}>
            {section === "chat" ? (
              state.selectedAgentName === agent.agent_name ? (
                <div className="agent-chat">
                  <Chat
                    state={state}
                    active={active}
                    draft={drafts[agent.agent_name] ?? ""}
                    onDraft={(value) =>
                      setDrafts((previous) => ({
                        ...previous,
                        [agent.agent_name]: value,
                      }))
                    }
                    canClearContext={false}
                    clearDialogOpen={false}
                    onClearDialogChange={() => {}}
                  />
                </div>
              ) : (
                <p className="document-loading">{t("flowConnecting")}</p>
              )
            ) : (
              <section
                className="agent-resource-page"
                aria-label={t(sectionLabel)}
                key={section}
              >
                {section === "document" &&
                  (agent.task_path ? (
                    <TaskDocument
                      state={state}
                      agent={agent}
                      editing={editing}
                      navigationBlocked={navigationBlocked}
                      onEditingChange={(value) => {
                        setEditing(value);
                        setNavigationBlocked(false);
                      }}
                    />
                  ) : (
                    <p className="document-loading">{t("documentLoading")}</p>
                  ))}
                {section === "manage" && (
                  <TaskEditor
                    state={state}
                    agent={agent}
                    onCreated={() => {}}
                  />
                )}
                {(section === "inbox" || section === "outbox") && (
                  <AgentResources
                    state={state}
                    agentName={agent.agent_name}
                    active={active}
                    inbox={section === "inbox"}
                    revision={revision}
                    showRefresh={false}
                  />
                )}
              </section>
            )}
          </div>
        ) : (
          <p className="document-loading">{t("noAgents")}</p>
        )}
      </section>
    </SplitPane>
  );
}
