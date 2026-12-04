import { useContext, useEffect, useState } from "react";
import {
  AlertCircle,
  Cable,
  FolderOpen,
  MessageCircle,
  Sparkles,
  Terminal,
} from "lucide-react";
import type { LaunchConfig } from "../../client/src/backend.ts";
import type { StudioState } from "../../client/src/protocol.ts";
import { errorText, translator } from "../../client/src/i18n.ts";
import { requiredCredential } from "../../client/src/reme-client.ts";
import { useBackendRequest } from "./backend-access.tsx";
import { useHost } from "./host.ts";
import { WorkspaceLayout } from "./workspace-titlebar.tsx";
import ConnectionList, { AddConnection } from "./connection-list.tsx";
import DeviceSettingsReset from "./device-settings-reset.tsx";
import BackendSettingsPanel from "./backend-settings.tsx";
import studioIcon from "../public/reme-app-icon.png";
import "./backend-setup.css";

/** Keep model-dependent pages behind setup while the management service stays reachable. */
export default function BackendSetup({
  state,
  onBlockingChange,
}: {
  state: StudioState;
  onBlockingChange: (blocking: boolean) => void;
}) {
  const { request, launch: status, setLaunch: setStatus } = useBackendRequest();
  const { action } = useHost();
  const t = translator(state.settings.language);
  const [adding, setAdding] = useState(false);
  const [resetCount, setResetCount] = useState(0);
  const [error, setError] = useState<unknown>(null);
  const mobile = useContext(WorkspaceLayout)?.mobile;
  const unconfigured =
    state.connection === "unconfigured" ||
    Boolean(mobile && !state.settings.connectionMode);
  const locked = state.connection === "locked";
  useEffect(() => {
    setStatus(undefined);
    setError(null);
    if (locked || unconfigured) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const next = await request<LaunchConfig>({
          type: "backend",
          action: "get_launch_config",
        });
        if (live) {
          setStatus(next);
          setError(null);
        }
      } catch (reason) {
        if (live) {
          setError(reason);
          if (!requiredCredential(reason))
            timer = setTimeout(() => void poll(), 2000);
        }
      }
    };
    queueMicrotask(() => {
      if (live) void poll();
    });
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [state.settings.endpoint, locked, unconfigured]);
  const setup = status?.answer.cli_args.config === "setup";
  const connecting = locked || (!state.clientInfo && !status);
  useEffect(() => {
    onBlockingChange(Boolean(setup || connecting));
  }, [setup, connecting, onBlockingChange]);
  if (!setup && !connecting) return null;
  return (
    <section className="backend-setup" aria-labelledby="backend-welcome-title">
      <div className="backend-setup-inner">
        <header className="backend-setup-header">
          <span className="backend-brand">
            <img src={studioIcon} width="28" height="28" alt="" />
            ReMe Studio
          </span>
          <div
            className="backend-language"
            role="group"
            aria-label={t("language")}
          >
            {(["zh", "en"] as const).map((language) => (
              <button
                key={language}
                type="button"
                lang={language}
                aria-label={language === "zh" ? "简体中文" : "English"}
                aria-pressed={state.settings.language === language}
                onClick={() => {
                  if (state.settings.language !== language)
                    void action({ type: "settings.update", language }).catch(
                      setError,
                    );
                }}
              >
                {language === "zh" ? "中文" : "EN"}
              </button>
            ))}
          </div>
        </header>
        <div className="backend-setup-layout">
          <aside className="backend-welcome">
            <span className="backend-welcome-eyebrow">MEET REMY</span>
            <h1 id="backend-welcome-title">{t("backendWelcomeTitle")}</h1>
            <p className="backend-welcome-hint">{t("backendWelcomeHint")}</p>
            <ul className="backend-welcome-features">
              {(
                [
                  [
                    MessageCircle,
                    "backendWelcomeChat",
                    "backendWelcomeChatHint",
                  ],
                  [
                    FolderOpen,
                    "backendWelcomeMemory",
                    "backendWelcomeMemoryHint",
                  ],
                  [
                    Sparkles,
                    "backendWelcomeProactive",
                    "backendWelcomeProactiveHint",
                  ],
                ] as const
              ).map(([Icon, label, hint]) => (
                <li key={label}>
                  <span className="backend-feature-icon">
                    <Icon size={19} aria-hidden />
                  </span>
                  <div>
                    <h2>{t(label)}</h2>
                    <p>{t(hint)}</p>
                  </div>
                </li>
              ))}
            </ul>
          </aside>
          <main className="backend-setup-content">
            <section
              className="backend-setup-connection"
              aria-labelledby="backend-connect-title"
            >
              <div className="backend-connection-heading">
                <span className="backend-connect-icon" aria-hidden>
                  <Cable size={20} />
                </span>
                <h2 id="backend-connect-title">{t("backendConnectTitle")}</h2>
                {Object.keys(state.connections).length > 0 && !adding && (
                  <AddConnection
                    language={state.settings.language}
                    onClick={() => setAdding(true)}
                  />
                )}
              </div>
              <ConnectionList
                key={resetCount}
                state={state}
                adding={adding}
                setAdding={setAdding}
              />
              {state.settingsError && (
                <p role="alert" className="action-error">
                  {state.settingsError}
                </p>
              )}
              {!locked && error != null && !requiredCredential(error) && (
                <div role="alert" className="backend-setup-error">
                  <AlertCircle size={17} aria-hidden />
                  <p>{errorText(error, state.settings.language)}</p>
                </div>
              )}
            </section>
            {(state.settingsRevision > 0 || state.settingsError) && (
              <details className="setup-recovery">
                <summary>{t("advancedSettings")}</summary>
                <DeviceSettingsReset
                  state={state}
                  onReset={() => {
                    setAdding(false);
                    setResetCount((key) => key + 1);
                  }}
                />
              </details>
            )}
            {locked || unconfigured ? null : setup ? (
              <>
                <div className="backend-setup-heading">
                  <h2>{t("backendSetupTitle")}</h2>
                  <p>{t("backendSetupHint")}</p>
                </div>
                <BackendSettingsPanel
                  key={status.metadata.run_id}
                  clientInfo={state.clientInfo}
                  language={state.settings.language}
                  active
                  setupLaunch={status}
                />
                <p className="backend-setup-later">{t("backendSetupLater")}</p>
              </>
            ) : (
              <div className="backend-setup-waiting">
                <p role="status">
                  {t(
                    status
                      ? "backendStarting"
                      : error
                        ? "backendConnectHelp"
                        : "backendConnecting",
                  )}
                </p>
                {!status && !requiredCredential(error) && (
                  <div className="backend-start-command">
                    <span>
                      <Terminal size={15} aria-hidden />
                      {t("backendStartCommand")}
                    </span>
                    <code>reme start config=setup</code>
                  </div>
                )}
              </div>
            )}
          </main>
        </div>
      </div>
    </section>
  );
}
