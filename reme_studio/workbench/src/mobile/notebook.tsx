import { ArrowRight, Plus, Search } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import { projectLabel } from "../../../client/src/notebook.ts";
import NotebookWorkspace from "../notebook/index.tsx";
import SelectField from "../select-field.tsx";
import MobileMenu from "./menu.tsx";
import MobilePage from "./page.tsx";

export default function MobileNotebook({ state }: { state: StudioState }) {
  const language = state.settings.language;
  const t = translator(language);
  return (
    <NotebookWorkspace
      state={state}
      stack
      expandProjects={false}
      render={(view) => {
        const list = !view.editing && !view.selected;
        return (
          <MobilePage
            title={list ? t("notebook") : view.detailLabel}
            actions={
              list && (
                <button
                  type="button"
                  className="titlebar-button"
                  aria-label={view.newLabel}
                  disabled={view.disabled}
                  onClick={view.openEditor}
                >
                  <Plus size={22} aria-hidden />
                </button>
              )
            }
            navigation={
              list && (
                <>
                  <MobileMenu
                    label={t("notebook")}
                    value={view.kind}
                    onSelect={view.selectKind}
                    items={[
                      { value: "todo", label: t("notebookTodos") },
                      { value: "idea", label: t("notebookIdeas") },
                    ]}
                  />
                  <div className="mobile-notebook-filters">
                    <SelectField
                      label={t("notebookProjectFilter")}
                      value={view.project}
                      onOpen={view.loadProjects}
                      onChange={view.selectProject}
                      options={view.projectNames.map((name) => ({
                        value: name,
                        label: name
                          ? projectLabel(name, language)
                          : t("notebookAllProjects"),
                      }))}
                    />
                    <form className="sidebar-search" onSubmit={view.search}>
                      <Search size={15} aria-hidden />
                      <input
                        aria-label={t("notebookSearch")}
                        placeholder={t("notebookSearch")}
                        value={view.queryDraft}
                        onChange={(event) =>
                          view.setQueryDraft(event.target.value)
                        }
                      />
                      <button type="submit" aria-label={t("searchAction")}>
                        <ArrowRight size={16} aria-hidden />
                      </button>
                    </form>
                  </div>
                </>
              )
            }
          >
            {view.content({})}
          </MobilePage>
        );
      }}
    />
  );
}
