import { RefreshCw } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import KnowledgeWorkspace, { sources } from "../knowledge/index.tsx";
import SplitPane, { SidebarHeading } from "./split-pane.tsx";
import "./knowledge.css";

export default function DesktopKnowledge({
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
    <KnowledgeWorkspace
      state={state}
      onNavigate={onNavigate}
      render={(view) => (
        <SplitPane
          name="knowledge"
          language={state.settings.language}
          collapsed={collapsed}
          sidebarAsContent={Boolean(
            collapsed && !view.selected && !view.showTimeline,
          )}
          path={
            view.selected
              ? [
                  { label: t("memory"), onSelect: view.closeDocument },
                  {
                    label: view.selected.split(/[\\/]/).at(-1) || view.selected,
                    title: view.selected,
                  },
                ]
              : [{ label: t("memory") }]
          }
          sidebar={
            <>
              <SidebarHeading title={t("memory")}>
                <button
                  type="button"
                  className="icon-button"
                  aria-label={t("refreshMemory")}
                  onClick={view.refresh}
                >
                  <RefreshCw
                    size={16}
                    aria-hidden
                    className={view.loading ? "spinning" : undefined}
                  />
                </button>
              </SidebarHeading>
              <nav
                className="memory-source-nav"
                aria-label={t("memorySources")}
              >
                <h3>{t("memorySources")}</h3>
                {sources.map(([id, Icon, label]) => (
                  <button
                    key={id}
                    type="button"
                    className="settings-nav-item"
                    aria-current={view.source === id ? "page" : undefined}
                    onClick={() => view.selectSource(id)}
                  >
                    <Icon size={16} aria-hidden />
                    {t(label)}
                  </button>
                ))}
              </nav>
              {view.search}
              {view.tags}
              {view.tree}
            </>
          }
        >
          {view.content}
        </SplitPane>
      )}
    />
  );
}
