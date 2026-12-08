import { CheckSquare, Lightbulb, Plus, RefreshCw } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import SplitPane, { SidebarHeading } from "./split-pane.tsx";
import NotebookWorkspace from "../notebook/index.tsx";

export default function DesktopNotebook({
  state,
  collapsed,
  onNavigate,
}: {
  state: StudioState;
  collapsed?: boolean;
  onNavigate?: () => void;
}) {
  const t = translator(state.settings.language);
  return (
    <NotebookWorkspace
      state={state}
      expandProjects={!collapsed}
      onNavigate={onNavigate}
      render={(view) => {
        const tabs = (
          <div
            className="source-tabs notebook-kind-tabs"
            data-kind={view.kind}
            role="group"
            aria-label={t("notebook")}
          >
            <button
              type="button"
              aria-pressed={view.kind === "todo"}
              className={view.kind === "todo" ? "active" : undefined}
              onClick={() => view.selectKind("todo")}
            >
              <CheckSquare size={15} aria-hidden />
              {t("notebookTodos")}
            </button>
            <button
              type="button"
              aria-pressed={view.kind === "idea"}
              className={view.kind === "idea" ? "active" : undefined}
              onClick={() => view.selectKind("idea")}
            >
              <Lightbulb size={15} aria-hidden />
              {t("notebookIdeas")}
            </button>
          </div>
        );
        return (
          <SplitPane
            name="notebook"
            className={"notebook-browser notebook-" + view.kind}
            language={state.settings.language}
            collapsed={collapsed}
            path={
              view.editing || view.selected
                ? [
                    { label: t("notebook"), onSelect: view.openList },
                    { label: view.detailLabel },
                  ]
                : [{ label: t("notebook") }]
            }
            sidebar={
              <>
                <SidebarHeading title={t("notebook")}>
                  <button
                    type="button"
                    className="icon-button"
                    disabled={view.disabled}
                    aria-label={t("notebookRefresh")}
                    onClick={view.refresh}
                  >
                    <RefreshCw
                      size={16}
                      aria-hidden
                      className={view.loading ? "spinning" : undefined}
                    />
                  </button>
                </SidebarHeading>
                <div className="sidebar-controls">{tabs}</div>
                {view.sidebar}
              </>
            }
          >
            {view.content({
              listNavigation: collapsed && tabs,
              listAction: (
                <button
                  className="primary notebook-new"
                  disabled={view.disabled || view.editing}
                  onClick={view.openEditor}
                >
                  <Plus size={16} aria-hidden />
                  {view.newLabel}
                </button>
              ),
            })}
          </SplitPane>
        );
      }}
    />
  );
}
