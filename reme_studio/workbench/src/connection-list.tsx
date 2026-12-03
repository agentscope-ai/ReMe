import {
  useContext,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { Ellipsis, Pencil, Plus, Trash2 } from "lucide-react";
import { errorText, translator, type Language } from "../../client/src/i18n.ts";
import type { StudioAction, StudioState } from "../../client/src/protocol.ts";
import { useHost } from "./host.ts";
import ConnectionForm, { connectionOptions } from "./connection-form.tsx";
import { WorkspaceLayout } from "./workspace-titlebar.tsx";
import ContextMenu from "./context-menu.tsx";

export function AddConnection({
  language,
  onClick,
}: {
  language: Language;
  onClick: () => void;
}) {
  const label = translator(language)("addConnection");
  return (
    <button
      type="button"
      className="titlebar-button"
      aria-label={label}
      title={label}
      onClick={onClick}
    >
      <Plus size={20} aria-hidden />
    </button>
  );
}

function ConnectionDialog({
  title,
  children,
  close,
  busy = false,
}: {
  title: string;
  children: ReactNode;
  close: () => void;
  busy?: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const mobile = useContext(WorkspaceLayout)?.mobile;
  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);
  return (
    <dialog
      ref={dialog}
      className="connection-dialog"
      data-mobile={mobile || undefined}
      aria-label={title}
      onCancel={(event) => {
        event.preventDefault();
        if (!busy && !dialog.current?.querySelector("fieldset:disabled"))
          close();
      }}
    >
      <h2>{title}</h2>
      {children}
    </dialog>
  );
}

export default function ConnectionList({
  state,
  adding,
  setAdding,
  setup = false,
}: {
  state: StudioState;
  adding: boolean;
  setup?: boolean;
  setAdding: (adding: boolean) => void;
}) {
  const { action } = useHost();
  const language = state.settings.language;
  const t = translator(language);
  const [editing, setEditing] = useState<string>();
  const [confirmation, setConfirmation] =
    useState<
      Extract<StudioAction, { type: "connection.forget" | "settings.reset" }>
    >();
  const removing =
    confirmation?.type === "connection.forget"
      ? confirmation.endpoint
      : undefined;
  const [formKey, setFormKey] = useState(0);
  const [menu, setMenu] = useState<{
    endpoint: string;
    anchor: HTMLButtonElement;
  }>();
  const [issue, setIssue] = useState<{ endpoint?: string; text: string }>();
  const [busy, setBusy] = useState(false);
  const entries = Object.entries(state.connections);
  const active = state.settings.connectionMode
    ? state.settings.endpoint
    : undefined;
  const empty = entries.length === 0;
  const duplicate = (endpoint: string) => {
    setAdding(false);
    setEditing(endpoint);
    setIssue({ endpoint, text: t("connectionExists") });
  };
  const run = async (
    request: Extract<
      StudioAction,
      {
        type:
          | "connection.connect"
          | "connection.forget"
          | "settings.reset"
          | "settings.reload";
      }
    >,
  ) => {
    setBusy(true);
    setIssue(undefined);
    try {
      await action(request);
      if (request.type === "settings.reset") {
        setFormKey((key) => key + 1);
      }
      setConfirmation(undefined);
    } catch (error) {
      if (request.type === "settings.reset") setConfirmation(undefined);
      setIssue({
        endpoint: "endpoint" in request ? request.endpoint : undefined,
        text: errorText(error, language),
      });
    } finally {
      setBusy(false);
    }
  };
  const close = () => {
    setAdding(false);
    setEditing(undefined);
    setConfirmation(undefined);
    setIssue(undefined);
  };
  return (
    <div className="connection-list">
      {empty && (
        <ConnectionForm key={formKey} state={state} onDuplicate={duplicate} />
      )}
      {(adding || (editing && state.connections[editing])) && (
        <ConnectionDialog
          title={t(adding ? "addConnection" : "editConnection")}
          close={close}
        >
          {!adding && editing && (
            <p className="connection-address">{editing}</p>
          )}
          {issue && issue.endpoint === editing && (
            <p className="action-error" role="alert">
              {issue.text}
            </p>
          )}
          <ConnectionForm
            key={adding ? "add" : editing}
            state={state}
            endpoint={adding ? undefined : editing}
            onClose={close}
            onDuplicate={duplicate}
          />
        </ConnectionDialog>
      )}
      {entries.map(([endpoint, item]) => {
        const current = endpoint === active;
        const { icon: Icon, label } = connectionOptions[item.mode];
        const name = item.name || t(label);
        const status =
          state.connection === "connected"
            ? "connected"
            : state.connection === "locked"
              ? "credentialNeeded"
              : state.connection === "error"
                ? "backendNotConnected"
                : "reconnecting";
        return (
          <div
            className="connection-item"
            key={endpoint}
            data-current={current || undefined}
          >
            <div className="connection-summary">
              <span className="connection-kind">
                <Icon size={21} strokeWidth={1.6} aria-hidden />
              </span>
              <h3>{name}</h3>
              <p className="connection-address">{endpoint}</p>
              <div className="connection-selection">
                {current ? (
                  <span className="status-pill">
                    <i
                      className={
                        state.connection === "connected"
                          ? "connection-dot online"
                          : "connection-dot"
                      }
                    />
                    {t(status)}
                  </span>
                ) : (
                  <button
                    type="button"
                    className="secondary"
                    disabled={busy || Boolean(state.pending?.streaming)}
                    aria-label={t("connectToEndpoint", { endpoint })}
                    onClick={() =>
                      void run({ type: "connection.connect", endpoint })
                    }
                  >
                    {t("connect")}
                  </button>
                )}
                {current &&
                  (state.connection === "reconnecting" ||
                    state.connection === "error") && (
                    <button
                      type="button"
                      className="secondary"
                      disabled={busy}
                      onClick={() =>
                        void run({ type: "connection.connect", endpoint })
                      }
                    >
                      {t("retry")}
                    </button>
                  )}
              </div>
              <button
                type="button"
                className="titlebar-button connection-more"
                aria-label={t("connectionActions", { name })}
                aria-haspopup="menu"
                aria-expanded={menu?.endpoint === endpoint}
                onClick={(event) =>
                  setMenu({ endpoint, anchor: event.currentTarget })
                }
              >
                <Ellipsis size={18} aria-hidden />
              </button>
            </div>
            {issue?.endpoint === endpoint && !editing && !removing && (
              <p role="alert" className="action-error">
                {issue.text}
              </p>
            )}
          </div>
        );
      })}
      {(!setup || !empty || state.settingsError) && (
        <div className="connection-recovery">
          {(state.settingsError || (issue && !issue.endpoint)) && (
            <button
              type="button"
              className="secondary"
              disabled={busy}
              onClick={() => void run({ type: "settings.reload" })}
            >
              {t("reloadDeviceSettings")}
            </button>
          )}
          <button
            type="button"
            className="secondary"
            disabled={busy || state.pending?.streaming}
            onClick={() => {
              setIssue(undefined);
              setConfirmation({
                type: "settings.reset",
                revision: state.settingsRevision,
              });
            }}
          >
            {t("resetDeviceSettings")}
          </button>
        </div>
      )}
      {issue && !issue.endpoint && !confirmation && (
        <p className="action-error" role="alert">
          {issue.text}
        </p>
      )}
      {confirmation && !adding && (
        <ConnectionDialog
          title={t(removing ? "forgetConnection" : "resetDeviceSettings")}
          close={close}
          busy={busy}
        >
          {removing ? (
            <>
              <p className="connection-address">{removing}</p>
              {removing === active && <p>{t("forgetActiveConnection")}</p>}
            </>
          ) : (
            <p>{t("resetDeviceSettingsHint")}</p>
          )}
          {issue && issue.endpoint === removing && (
            <p className="action-error" role="alert">
              {issue.text}
            </p>
          )}
          <footer>
            <button className="secondary" disabled={busy} onClick={close}>
              {t("cancel")}
            </button>
            <button
              className="primary"
              disabled={busy}
              onClick={() => void run(confirmation)}
            >
              {t(removing ? "forgetConnection" : "resetDeviceSettings")}
            </button>
          </footer>
        </ConnectionDialog>
      )}
      {menu && (
        <ContextMenu
          anchor={menu.anchor}
          size={{ width: 206, height: 140 }}
          onClose={() => setMenu(undefined)}
          items={[
            {
              id: "edit",
              label: t("editConnection"),
              icon: Pencil,
              select: () => {
                setAdding(false);
                setConfirmation(undefined);
                setEditing(menu.endpoint);
                setIssue(undefined);
              },
            },
            {
              id: "forget",
              label: t("forgetConnection"),
              icon: Trash2,
              disabled:
                busy ||
                (active === menu.endpoint && Boolean(state.pending?.streaming)),
              select: () => {
                setAdding(false);
                setEditing(undefined);
                setConfirmation({
                  type: "connection.forget",
                  endpoint: menu.endpoint,
                });
                setIssue(undefined);
              },
            },
          ]}
        />
      )}
    </div>
  );
}
