import { Bell, ChevronRight, Inbox, Plus, Workflow } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import { runtimeLabel } from "../tasks/runtime-label.ts";
import TaskWorkspace from "../tasks/index.tsx";
import {
  taskDirectory,
  taskSections,
  type TaskLocation,
  type TaskSection,
} from "../tasks/location.ts";
import MobileTaskOverview from "./task-overview.tsx";
import MobileChat from "./chat.tsx";
import MobileMenu from "./menu.tsx";
import MobilePage from "./page.tsx";
import "./tasks.css";

export default function MobileTasks({ state }: { state: StudioState }) {
  const t = translator(state.settings.language);
  const canCreate = Boolean(
    state.clientInfo?.jobs.includes("manage_proactive_runtime"),
  );
  return (
    <TaskWorkspace
      state={state}
      initialLocation={taskDirectory}
      Chat={MobileChat}
      renderOverview={(select) => (
        <MobileTaskOverview state={state} onSelect={select} />
      )}
      render={(view) => {
        const { section } = view.location;
        const directory = section === "directory";
        return (
          <MobilePage
            directory={directory}
            title={view.label ?? view.title}
            contentKey={JSON.stringify(view.location)}
            actions={view.actions}
            navigation={
              view.name && (
                <MobileMenu
                  label={view.label!}
                  value={section}
                  disabled={view.editing}
                  items={taskSections.map(([value, key]) => ({
                    value,
                    label: t(key),
                  }))}
                  onSelect={(section) =>
                    view.select({
                      agentName: view.name!,
                      section: section as TaskSection,
                    })
                  }
                />
              )
            }
          >
            {directory ? (
              <TaskDirectory
                state={state}
                select={view.select}
                canCreate={canCreate && !view.busy && !view.editing}
              />
            ) : (
              view.content
            )}
          </MobilePage>
        );
      }}
    />
  );
}

function TaskDirectory({
  state,
  select,
  canCreate,
}: {
  state: StudioState;
  select: (location: TaskLocation) => void;
  canCreate: boolean;
}) {
  const t = translator(state.settings.language);
  const agents = (state.agents ?? []).filter(
    (agent) => agent.agent_type !== "chat",
  );
  return (
    <div className="mobile-task-directory">
      <section className="mobile-settings-links">
        {(
          [
            ["overview", "proactiveOverview", Workflow],
            ["remy-inbox", "flowRemyInbox", Inbox],
            ["reminders", "flowReminders", Bell],
          ] as const
        ).map(([section, key, Icon]) => (
          <button
            type="button"
            key={section}
            className="mobile-setting-link"
            onClick={() => select({ section })}
          >
            <Icon size={20} aria-hidden />
            <span>{t(key)}</span>
            <ChevronRight size={16} aria-hidden />
          </button>
        ))}
      </section>
      <section>
        <header>
          <h2>Proactive Runtime</h2>
          <button
            type="button"
            className="icon-button"
            aria-label={t("taskCreate")}
            disabled={!canCreate}
            onClick={() => select({ section: "create" })}
          >
            <Plus size={20} aria-hidden />
          </button>
        </header>
        <div className="mobile-settings-links">
          {agents.map(({ agent_name, status }) => (
            <button
              key={agent_name}
              type="button"
              className="mobile-setting-link"
              onClick={() => select({ section: "chat", agentName: agent_name })}
            >
              <span>{runtimeLabel(agent_name, t)}</span>
              {status === "active" && <small>{t("running")}</small>}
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
