import { useState } from "react";
import { Cable, Ellipsis, Pencil, Plus, Trash2 } from "lucide-react";
import {
  errorText,
  translator,
  type Language,
} from "../../../client/src/i18n.ts";
import type {
  StudioAction,
  StudioState,
} from "../../../client/src/protocol.ts";
import { useHost } from "../host.ts";
import ConnectionForm from "./connection-form.tsx";
import { connectionOptions } from "../connection-form-model.ts";
import { connectionName } from "../../../client/src/settings.ts";
import { SettingsDialog } from "../ui.tsx";
import ContextMenu from "../context-menu.tsx";
import "./connections.css";

type ConnectionRequest = Extract<
  StudioAction,
  { type: "connection.connect" | "connection.forget" }
>;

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

export default function ConnectionList({
  state,
  adding,
  setAdding,
}: {
  state: StudioState;
  adding: boolean;
  setAdding: (adding: boolean) => void;
}) {
  const { action } = useHost();
  const language = state.settings.language;
  const t = translator(language);
  const [editing, setEditing] = useState<string>();
  const [removing, setRemoving] = useState<string>();
  const [menu, setMenu] = useState<{
    endpoint: string;
    anchor: HTMLButtonElement;
  }>();
  const [issue, setIssue] = useState<{ endpoint: string; text: string }>();
  const [pending, setPending] = useState<ConnectionRequest>();
  const busy = pending !== undefined;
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
  const run = async (request: ConnectionRequest) => {
    setPending(request);
    setIssue(undefined);
    try {
      await action(request);
      setRemoving(undefined);
    } catch (error) {
      setIssue({
        endpoint: request.endpoint,
        text: errorText(error, language),
      });
    } finally {
      setPending(undefined);
    }
  };
  const close = () => {
    setAdding(false);
    setEditing(undefined);
    setRemoving(undefined);
    setIssue(undefined);
  };
  return (
    <>
      {empty && <ConnectionForm state={state} onDuplicate={duplicate} />}
      {(adding || (editing && state.connections[editing])) && (
        <SettingsDialog
          title={t(adding ? "addConnection" : "editConnection")}
          close={close}
        >
          {!adding && editing && (
            <p className="mobile-connection-address">{editing}</p>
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
        </SettingsDialog>
      )}
      {entries.map(([endpoint, item]) => {
        const current = endpoint === active;
        const connecting =
          pending?.type === "connection.connect" &&
          pending.endpoint === endpoint;
        const { icon: Icon, label } = connectionOptions[item.mode];
        const name =
          item.name ||
          (item.mode === "local" ? t(label) : connectionName(endpoint));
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
            className="mobile-connection-item"
            key={endpoint}
            data-current={current || undefined}
          >
            <div className="mobile-connection-summary">
              <span className="mobile-connection-kind">
                <Icon size={21} strokeWidth={1.6} aria-hidden />
              </span>
              <h3>{name}</h3>
              <p className="mobile-connection-address">{endpoint}</p>
              <div className="mobile-connection-selection">
                {current ? (
                  <span className="status-pill" data-status={status}>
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
                    aria-busy={connecting || undefined}
                    aria-label={
                      connecting
                        ? t("reconnecting")
                        : t("connectToEndpoint", { endpoint })
                    }
                    onClick={() =>
                      void run({ type: "connection.connect", endpoint })
                    }
                  >
                    {t(connecting ? "reconnecting" : "connect")}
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
                      {t(connecting ? "reconnecting" : "retry")}
                    </button>
                  )}
              </div>
              <button
                type="button"
                className="titlebar-button mobile-connection-more"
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
      {removing && !adding && (
        <SettingsDialog
          title={t("forgetConnection")}
          close={close}
          busy={busy}
          confirm={{
            cancelLabel: t("cancel"),
            disabled: removing === active && Boolean(state.pending?.streaming),
            submit: () =>
              void run({ type: "connection.forget", endpoint: removing }),
          }}
        >
          <p className="mobile-connection-address">{removing}</p>
          {removing === active && <p>{t("forgetActiveConnection")}</p>}
          {issue && issue.endpoint === removing && (
            <p className="action-error" role="alert">
              {issue.text}
            </p>
          )}
        </SettingsDialog>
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
                setRemoving(undefined);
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
                setRemoving(menu.endpoint);
                setIssue(undefined);
              },
            },
          ]}
        />
      )}
    </>
  );
}

export function SetupConnections({ state }: { state: StudioState }) {
  const [adding, setAdding] = useState(false);
  const { language } = state.settings;
  const t = translator(language);
  return (
    <>
      <div className="backend-connection-heading">
        <span className="backend-connect-icon" aria-hidden>
          <Cable size={20} />
        </span>
        <h2 id="backend-connect-title">{t("backendConnectTitle")}</h2>
        {Object.keys(state.connections).length > 0 && !adding && (
          <AddConnection language={language} onClick={() => setAdding(true)} />
        )}
      </div>
      <ConnectionList state={state} adding={adding} setAdding={setAdding} />
    </>
  );
}
