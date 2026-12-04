import { RefreshCw } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import KnowledgeWorkspace, { sources } from "../knowledge/index.tsx";
import MobileMenu from "./menu.tsx";
import MobilePage from "./page.tsx";

export default function MobileKnowledge({ state }: { state: StudioState }) {
  const t = translator(state.settings.language);
  return (
    <KnowledgeWorkspace
      state={state}
      stack
      render={(view) => {
        const directory = !view.selected;
        return (
          <MobilePage
            title={
              view.selected
                ? view.selected.split(/[\\/]/).at(-1) || view.selected
                : t("memory")
            }
            contentKey={view.selected || view.source}
            actions={
              !view.selected && (
                <button
                  type="button"
                  className="titlebar-button"
                  aria-label={t("refreshMemory")}
                  onClick={view.refresh}
                >
                  <RefreshCw size={20} aria-hidden />
                </button>
              )
            }
            navigation={
              directory && (
                <>
                  <MobileMenu
                    label={t("memorySources")}
                    value={view.source}
                    items={sources.map(([value, , key]) => ({
                      value,
                      label: t(key),
                    }))}
                    onSelect={view.selectSource}
                  />
                  {view.search}
                </>
              )
            }
          >
            {!view.showTimeline && (
              <div className="mobile-memory-directory" hidden={!directory}>
                {view.tags}
                {view.tree}
              </div>
            )}
            {view.showTimeline && directory && view.tags && (
              <div className="mobile-memory-tags">{view.tags}</div>
            )}
            {(view.selected || view.showTimeline) && view.content}
          </MobilePage>
        );
      }}
    />
  );
}
