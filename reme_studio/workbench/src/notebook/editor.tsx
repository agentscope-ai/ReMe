import { translator, type Language } from "../../../client/src/i18n.ts";
import { useId } from "react";
import {
  DEFAULT_PROJECT,
  projectLabel,
  projectValue,
  type NotebookKind,
} from "../../../client/src/notebook.ts";

import { DetailHeading } from "../timeline.tsx";
import TemporalField from "../mobile/temporal-field.tsx";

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
}: {
  kind: NotebookKind;
  draft: RecordDraft;
  onChange: (draft: RecordDraft) => void;
  onSave: () => void;
  onCancel: () => void;
  busy: boolean;
  language: Language;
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
      <label>
        <span>{t("notebookProject")}</span>
        <input
          aria-label={t("notebookProject")}
          value={
            draft.project === DEFAULT_PROJECT
              ? projectLabel(draft.project, language)
              : draft.project
          }
          placeholder={t("notebookDefaultProject")}
          disabled={busy}
          maxLength={100000}
          onChange={(event) =>
            onChange({
              ...draft,
              project: projectValue(event.target.value, language),
            })
          }
        />
      </label>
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
