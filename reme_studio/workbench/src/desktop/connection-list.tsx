import { useState, type ReactNode } from "react";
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

function AddConnection({
  language,
  onClick,
  labeled = false,
}: {
  language: Language;
  onClick: () => void;
  labeled?: boolean;
}) {
  const label = translator(language)("addConnection");
  return (
    <button
      type="button"
      className={
        labeled ? "secondary desktop-connection-add" : "titlebar-button"
      }
      aria-label={labeled ? undefined : label}
      title={labeled ? undefined : label}
      onClick={onClick}
    >
      <Plus size={labeled ? 16 : 20} aria-hidden />
      {labeled && label}
    </button>
  );
}

function ConnectionList({
  state,
  adding,
  setAdding,
  scope,
}: {
  state: StudioState;
  adding: boolean;
  setAdding: (adding: boolean) => void;
  scope?: "local" | "remote";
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
  const entries = Object.entries(state.connections).filter(
    ([, item]) => !scope || (scope === "local") === (item.mode === "local"),
  );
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
      {empty && scope !== "local" && (
        <ConnectionForm state={state} onDuplicate={duplicate} />
      )}
      {(adding || (editing && state.connections[editing])) && (
        <SettingsDialog
          title={t(adding ? "addConnection" : "editConnection")}
          close={close}
        >
          {!adding && editing && (
            <p className="desktop-connection-address">{editing}</p>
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
            : state.connection === "connecting"
              ? "backendConnecting"
              : state.connection === "locked"
                ? "credentialNeeded"
                : state.connection === "error"
                  ? "backendNotConnected"
                  : "reconnecting";
        return (
          <div
            className="desktop-connection-item"
            key={endpoint}
            data-current={current || undefined}
          >
            <div className="desktop-connection-summary">
              <span className="desktop-connection-kind">
                <Icon size={21} strokeWidth={1.6} aria-hidden />
              </span>
              <h3>{name}</h3>
              <p className="desktop-connection-address">{endpoint}</p>
              <div className="desktop-connection-selection">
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
                {current && state.connection === "locked" && (
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => setEditing(endpoint)}
                  >
                    {t("editConnection")}
                  </button>
                )}
              </div>
              <button
                type="button"
                className="titlebar-button desktop-connection-more"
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
          <p className="desktop-connection-address">{removing}</p>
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
            ...(state.connections[menu.endpoint]?.builtIn
              ? []
              : [
                  {
                    id: "forget",
                    label: t("forgetConnection"),
                    icon: Trash2,
                    disabled:
                      busy ||
                      (active === menu.endpoint &&
                        Boolean(state.pending?.streaming)),
                    select: () => {
                      setAdding(false);
                      setEditing(undefined);
                      setRemoving(menu.endpoint);
                      setIssue(undefined);
                    },
                  },
                ]),
          ]}
        />
      )}
    </>
  );
}

export function DesktopConnections({
  state,
  native,
  welcome = false,
  localSetup,
  localStatus,
  remoteStatus,
  busy,
}: {
  state: StudioState;
  native: boolean;
  welcome?: boolean;
  localSetup?: ReactNode;
  localStatus?: ReactNode;
  remoteStatus?: ReactNode;
  busy?: boolean;
}) {
  const [tab, setTab] = useState<"local" | "remote">();
  const [adding, setAdding] = useState(false);
  const { language, connectionMode, endpoint } = state.settings;
  const t = translator(language);
  const currentScope =
    connectionMode && connectionMode !== "local" ? "remote" : "local";
  const selected = tab ?? currentScope;
  const scope = native ? selected : undefined;
  const current = connectionMode ? state.connections[endpoint] : undefined;
  const canAdd =
    scope !== "local" &&
    Object.values(state.connections).some(
      (item) => !scope || item.mode !== "local",
    );
  return (
    <div
      className={
        welcome
          ? "desktop-connections backend-setup-connection"
          : "desktop-connections"
      }
    >
      {welcome && (
        <header className="backend-connection-heading">
          <span className="backend-connect-icon" aria-hidden>
            <Cable size={20} />
          </span>
          <h2>{t("backendConnectTitle")}</h2>
        </header>
      )}
      {(native || canAdd) && (
        <div className="desktop-connection-toolbar">
          {native && (
            <div
              className="desktop-connection-tabs"
              role="group"
              aria-label={t("connectionMode")}
            >
              {(["local", "remote"] as const).map((kind) => (
                <button
                  key={kind}
                  type="button"
                  aria-pressed={selected === kind}
                  disabled={busy}
                  onClick={() => {
                    setTab(kind);
                    setAdding(false);
                  }}
                >
                  {t(kind === "local" ? "localConnection" : "remoteConnection")}
                </button>
              ))}
            </div>
          )}
          {native && current && selected !== currentScope && (
            <span className="desktop-connection-current" title={endpoint}>
              {t("currentService", {
                name:
                  current.name ||
                  (current.mode === "local"
                    ? t("localService")
                    : connectionName(endpoint)),
              })}
            </span>
          )}
          {canAdd && (
            <AddConnection
              language={language}
              onClick={() => setAdding(true)}
              labeled
            />
          )}
        </div>
      )}
      {scope === "local" && localSetup ? (
        localSetup
      ) : (
        <div className="setting-group">
          <ConnectionList
            key={scope}
            state={state}
            scope={scope}
            adding={adding}
            setAdding={setAdding}
          />
        </div>
      )}
      {scope === "local" ? localStatus : remoteStatus}
    </div>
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
