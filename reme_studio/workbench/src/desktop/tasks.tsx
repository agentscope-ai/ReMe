import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import ProactiveOverview from "../proactive/index.tsx";
import SplitPane from "./split-pane.tsx";
import TaskWorkspace from "../tasks/index.tsx";
import TaskSidebar from "./task-sidebar.tsx";
import DesktopChat from "./chat.tsx";

export default function DesktopTasks({
  state,
  collapsed,
  onNavigate,
}: {
  state: StudioState;
  collapsed?: boolean;
  onNavigate?: () => void;
}) {
  const t = translator(state.settings.language);
  const title = t("proactiveIntelligence");
  return (
    <TaskWorkspace
      state={state}
      initialLocation={{ section: "overview" }}
      Chat={DesktopChat}
      renderOverview={(select) => (
        <ProactiveOverview
          state={state}
          onSelect={select}
          showCreateActions={collapsed}
        />
      )}
      onNavigate={onNavigate}
      render={(view) => (
        <SplitPane
          name="tasks"
          language={state.settings.language}
          collapsed={collapsed}
          path={
            view.location.section === "overview"
              ? [{ label: title }]
              : [
                  {
                    label: title,
                    onSelect: () => view.select({ section: "overview" }),
                  },
                  ...(view.name && view.location.section !== "chat"
                    ? [
                        {
                          label: view.label!,
                          onSelect: () =>
                            view.select({
                              agentName: view.name!,
                              section: "chat",
                            }),
                        },
                      ]
                    : []),
                  {
                    label:
                      view.location.section === "chat" && view.name
                        ? view.label!
                        : view.title,
                  },
                ]
          }
          actions={view.actions}
          sidebar={
            <TaskSidebar
              state={state}
              location={view.location}
              busy={view.busy}
              onSelect={view.select}
              onToggle={view.toggle}
              onToggleSource={view.toggleSource}
              onReveal={view.reveal}
            />
          }
        >
          {view.content}
        </SplitPane>
      )}
    />
  );
}
