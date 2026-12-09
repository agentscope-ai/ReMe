import { useEffect, useState } from "react";
import { Ellipsis, Eraser } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import AgentSidebar from "./remy-sidebar.tsx";
import RemyWorkspace, { type RemyProps } from "../agent-workspace.tsx";
import ContextMenu, { type MenuPosition } from "../context-menu.tsx";
import SplitPane from "./split-pane.tsx";
import DesktopChat from "./chat.tsx";

export default function DesktopRemy(
  props: RemyProps & { collapsed?: boolean },
) {
  const { state, collapsed, canClearContext, onClearDialogChange } = props;
  const t = translator(state.settings.language);
  const [menu, setMenu] = useState<MenuPosition | null>(null);
  useEffect(() => setMenu(null), [state.activePage]);
  return (
    <RemyWorkspace
      {...props}
      Chat={DesktopChat}
      render={({ section, title, navigate, actions, content }) => (
        <SplitPane
          name="remy"
          language={state.settings.language}
          collapsed={collapsed}
          path={
            section === "chat"
              ? [{ label: "Remy" }]
              : [
                  { label: "Remy", onSelect: () => navigate("chat") },
                  { label: title },
                ]
          }
          sidebar={
            <AgentSidebar state={state} section={section} onSelect={navigate} />
          }
          actions={
            section === "chat" ? (
              <div className="remy-page-actions">
                <button
                  type="button"
                  className="titlebar-button"
                  aria-label={t("sectionActions", {
                    name: t("conversationTab"),
                  })}
                  aria-haspopup="menu"
                  aria-expanded={Boolean(menu)}
                  onClick={(event) => {
                    event.currentTarget.focus({ preventScroll: true });
                    const bounds = event.currentTarget.getBoundingClientRect();
                    setMenu(
                      menu
                        ? null
                        : { x: bounds.right - 200, y: bounds.bottom + 6 },
                    );
                  }}
                >
                  <Ellipsis size={17} aria-hidden />
                </button>
              </div>
            ) : (
              actions
            )
          }
        >
          {content}
          {state.activePage === "remy" && section === "chat" && menu && (
            <ContextMenu
              position={menu}
              size={{ width: 200, height: 380 }}
              onClose={() => setMenu(null)}
              items={[
                {
                  id: "clear-context",
                  label: t("clearContext"),
                  icon: Eraser,
                  disabled: !canClearContext,
                  select: () => onClearDialogChange(true),
                },
              ]}
            />
          )}
        </SplitPane>
      )}
    />
  );
}
