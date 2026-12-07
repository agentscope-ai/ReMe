import { translator, type Language } from "../../../client/src/i18n.ts";
import { useId } from "react";
import type {
  NotebookKind,
  NotebookProjects,
} from "../../../client/src/notebook.ts";

import { DetailHeading } from "../timeline.tsx";
import TemporalField from "../mobile/temporal-field.tsx";
import ProjectField from "./project-field.tsx";

export interface RecordDraft {
  id?: string;
  project: string;
  text: string;
  due_date: string;
}

export default function RecordEditor({
  kind,
  draft,
  onChange,
  onSave,
  onCancel,
  busy,
  language,
  projects,
  projectsLoading,
  projectsError,
  retryProjects,
}: {
  kind: NotebookKind;
  draft: RecordDraft;
  onChange: (draft: RecordDraft) => void;
  onSave: () => void;
  onCancel: () => void;
  busy: boolean;
  language: Language;
  projects: NotebookProjects["items"];
  projectsLoading: boolean;
  projectsError?: string;
  retryProjects: () => void;
}) {
  const t = translator(language);
  const dueId = useId();
  return (
    <form
      className="detail-article notebook-editor"
      onSubmit={(event) => {
        event.preventDefault();
        onSave();
      }}
    >
      <DetailHeading
        title={t(
          draft.id
            ? "notebookEdit"
            : kind === "todo"
              ? "notebookNewTodo"
              : "notebookNewIdea",
        )}
        actions={
          <>
            <button
              type="button"
              className="subtle"
              disabled={busy}
              onClick={onCancel}
            >
              {t("documentDiscard")}
            </button>
            <button className="primary" disabled={busy || !draft.text.trim()}>
              {t(busy ? "notebookSaving" : "notebookSave")}
            </button>
          </>
        }
      />
      <label>
        <span>{t("notebookText")}</span>
        <textarea
          autoFocus
          required
          aria-label={t("notebookText")}
          rows={3}
          maxLength={100000}
          value={draft.text}
          placeholder={t("notebookTextPlaceholder")}
          disabled={busy}
          onChange={(event) => onChange({ ...draft, text: event.target.value })}
        />
      </label>
      <ProjectField
        value={draft.project}
        projects={projects}
        loading={projectsLoading}
        error={projectsError}
        retry={retryProjects}
        disabled={busy}
        language={language}
        kind={kind}
        onChange={(project) => onChange({ ...draft, project })}
      />
      {kind === "todo" && (
        <div className="notebook-date-field">
          <label htmlFor={dueId}>{t("notebookDeadline")}</label>
          <TemporalField
            id={dueId}
            type="date"
            label={t("notebookDeadline")}
            language={language}
            value={draft.due_date}
            disabled={busy}
            onChange={(due_date) => onChange({ ...draft, due_date })}
          />
        </div>
      )}
    </form>
  );
}
