import { Fragment, useEffect, useState, type ReactNode } from "react";
import {
  AlertCircle,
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
import { useMobileLayout } from "./mobile/context.ts";
import DeviceSettingsReset from "./device-settings-reset.tsx";
import { DesktopConnections } from "./desktop/connection-list.tsx";
import BackendSettingsPanel from "./backend-settings.tsx";
import studioIcon from "../public/reme-app-icon.png";
import "./backend-setup.css";

/** Keep model-dependent pages behind setup while the management service stays reachable. */
export default function BackendSetup({
  desktop = false,
  state,
  onBlockingChange,
  connections,
}: {
  desktop?: boolean;
  state: StudioState;
  onBlockingChange: (blocking: boolean) => void;
  connections: ReactNode;
}) {
  const { request, launch: status, setLaunch: setStatus } = useBackendRequest();
  const { action } = useHost();
  const t = translator(state.settings.language);
  const [resetCount, setResetCount] = useState(0);
  const [error, setError] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);
  const mobile = useMobileLayout() !== null;
  const app = desktop || mobile;
  const unconfigured =
    state.connection === "unconfigured" ||
    Boolean(mobile && !state.settings.connectionMode);
  const locked = state.connection === "locked";
  const canChat = state.clientInfo?.jobs.includes("ask_agent");
  const showRecovery = mobile
    ? Boolean(state.settingsError) ||
      (Boolean(state.settings.connectionMode) &&
        (locked ||
          state.connection === "reconnecting" ||
          state.connection === "error"))
    : state.settingsRevision > 0 || Boolean(state.settingsError);
  useEffect(() => {
    setError(null);
    if (locked || unconfigured) {
      setStatus(undefined);
      return;
    }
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
          if (
            app &&
            next.answer.cli_args.config === "setup" &&
            !next.metadata.desktop_owned
          )
            timer = setTimeout(() => void poll(), 2000);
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
  }, [state.settings.endpoint, canChat, locked, unconfigured, app]);
  const setup = status?.answer.cli_args.config === "setup";
  const connecting = locked || (!state.clientInfo && !status);
  const localSetup = Boolean(
    desktop && setup && status?.metadata.desktop_owned,
  );
  const remoteSetup = app && setup && !localSetup;
  useEffect(() => {
    onBlockingChange(Boolean(setup || connecting));
  }, [setup, connecting, onBlockingChange]);
  if (!setup && !connecting) return null;
  const setupError = !locked && error != null && !requiredCredential(error) && (
    <div role="alert" className="backend-setup-error">
      <AlertCircle size={17} aria-hidden />
      <p>{errorText(error, state.settings.language)}</p>
    </div>
  );
  const remoteStatus = remoteSetup && (
    <p role="status" className="backend-setup-waiting">
      {t("backendRemoteSetupRequired")}
    </p>
  );
  const panel = setup && status && !locked && !unconfigured && (
    <BackendSettingsPanel
      key={localSetup ? undefined : status.metadata.run_id}
      clientInfo={state.clientInfo}
      language={state.settings.language}
      active
      setupLaunch={status}
      onBusyChange={localSetup ? setStarting : undefined}
    />
  );
  return (
    <section
      className="backend-setup"
      data-mobile={mobile || undefined}
      data-app={app || undefined}
      aria-labelledby="backend-welcome-title"
    >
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
            {!mobile && (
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
            )}
          </aside>
          <main className="backend-setup-content">
            {desktop ? (
              <DesktopConnections
                key={resetCount}
                state={state}
                native
                welcome
                localSetup={localSetup ? panel : undefined}
                localStatus={
                  state.settings.connectionMode === "local" &&
                  (remoteStatus || setupError)
                }
                remoteStatus={
                  state.settings.connectionMode !== "local" &&
                  (remoteStatus || setupError)
                }
                busy={starting}
              />
            ) : (
              <section
                className="backend-setup-connection"
                aria-labelledby="backend-connect-title"
              >
                <Fragment key={resetCount}>{connections}</Fragment>
                {state.settingsError && (
                  <p role="alert" className="action-error">
                    {state.settingsError}
                  </p>
                )}
                {setupError}
              </section>
            )}
            {desktop && state.settingsError && (
              <p role="alert" className="action-error">
                {state.settingsError}
              </p>
            )}
            {mobile && remoteStatus}
            {showRecovery &&
              (!app ||
                Boolean(state.settingsError) ||
                (mobile && !unconfigured && !setup)) && (
                <details className="setup-recovery">
                  <summary>
                    {t(mobile ? "setupRecovery" : "advancedSettings")}
                  </summary>
                  <DeviceSettingsReset
                    state={state}
                    desktop={desktop}
                    onReset={() => setResetCount((key) => key + 1)}
                  />
                </details>
              )}
            {!app &&
              (locked || unconfigured ? null : setup ? (
                <>
                  <div className="backend-setup-heading">
                    <h2>{t("backendSetupTitle")}</h2>
                    <p>{t("backendSetupHint")}</p>
                  </div>
                  {panel}
                  <p className="backend-setup-later">
                    {t("backendSetupLater")}
                  </p>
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
                  {!desktop && !status && !requiredCredential(error) && (
                    <div className="backend-start-command">
                      <span>
                        <Terminal size={15} aria-hidden />
                        {t("backendStartCommand")}
                      </span>
                      <code>reme start config=setup</code>
                    </div>
                  )}
                </div>
              ))}
          </main>
        </div>
      </div>
    </section>
  );
}
