import { useEffect, useState } from "react";
import type { StudioState } from "../../../client/src/protocol.ts";
import { errorText, translator, UiError } from "../../../client/src/i18n.ts";
import { useHost } from "../host.ts";
import DocumentEditor from "../knowledge/DocumentEditor.tsx";
import DocumentPreview from "../knowledge/DocumentPreview.tsx";
import { useWorkspace } from "../resources.ts";

export default function TaskDocument({
  state,
  path,
  lastCompletedAt,
  editing,
  navigationBlocked,
  onEditingChange,
}: {
  state: StudioState;
  path: string;
  lastCompletedAt: string | null;
  editing: boolean;
  navigationBlocked: boolean;
  onEditingChange: (editing: boolean) => void;
}) {
  const request = useWorkspace();
  const { action } = useHost();
  const t = translator(state.settings.language);
  const [document, setDocument] = useState<{
    content: string;
    mtime?: string;
  }>();
  const [error, setError] = useState<unknown>(null);
  const [retry, setRetry] = useState(0);
  const canLoad = state.clientInfo?.jobs.includes("load_file");
  const canSave = state.clientInfo?.jobs.includes("save_file");
  useEffect(() => {
    if (editing) return;
    let live = true;
    setDocument(undefined);
    setError(null);
    if (!canLoad) {
      setError(new UiError("missingJob", { job: "load_file" }));
      return;
    }
    void request<string>({ type: "load", path })
      .then(({ answer, metadata }) => {
        if (live)
          setDocument({
            content: answer,
            mtime:
              typeof metadata.mtime === "string" ? metadata.mtime : undefined,
          });
      })
      .catch((reason) => {
        if (live) setError(reason);
      });
    return () => {
      live = false;
    };
  }, [path, lastCompletedAt, editing, retry, canLoad]);
  return (
    <div className="agent-document document-pane">
      {error != null ? (
        <p className="action-error" role="alert">
          {errorText(error, state.settings.language)}{" "}
          <button
            type="button"
            className="subtle"
            onClick={() => setRetry((value) => value + 1)}
          >
            {t("retry")}
          </button>
        </p>
      ) : !document ? (
        <p className="document-loading">{t("documentLoading")}</p>
      ) : editing && document.mtime ? (
        <DocumentEditor
          path={path}
          content={document.content}
          mtime={document.mtime}
          language={state.settings.language}
          page="tasks"
          active={state.activePage === "tasks"}
          navigationBlocked={navigationBlocked}
          save={async (content) => {
            if (
              !canSave ||
              !document.mtime ||
              !content.trim() ||
              content.length > 100000
            )
              throw new UiError("invalidWorkspaceRequest");
            await request({
              type: "save",
              path,
              content,
              expectedMtime: document.mtime,
            });
          }}
          onClose={() => onEditingChange(false)}
        />
      ) : (
        <DocumentPreview
          path={path}
          content={document.content}
          mtime={document.mtime}
          language={state.settings.language}
          onCopy={(text) => action({ type: "clipboard.copy", text })}
          onEdit={
            canSave && document.mtime ? () => onEditingChange(true) : undefined
          }
          onLink={(url) =>
            void action({
              type: "link.open",
              url,
              sourcePath: path,
            }).catch(setError)
          }
        />
      )}
    </div>
  );
}
