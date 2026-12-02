import { useEffect, useState } from "react";
import {
  ArrowRight,
  AlertCircle,
  Cable,
  Check,
  Circle,
  FolderOpen,
  MessageCircle,
  Sparkles,
  Terminal,
} from "lucide-react";
import type { LaunchConfig } from "../../client/src/backend.ts";
import type { StudioState } from "../../client/src/protocol.ts";
import { errorText, translator } from "../../client/src/i18n.ts";
import {
  BackendUnlock,
  needsBackendToken,
  useBackendRequest,
} from "./backend-access.tsx";
import { useHost } from "./host.ts";
import BackendSettingsPanel from "./backend-settings.tsx";
import studioIcon from "../public/reme-app-icon.png";
import "./backend-setup.css";

/** Keep model-dependent pages behind setup while the management service stays reachable. */
export default function BackendSetup({
  state,
  editableEndpoint,
  onBlockingChange,
}: {
  state: StudioState;
  editableEndpoint: boolean;
  onBlockingChange: (blocking: boolean) => void;
}) {
  const { request, launch: status, setLaunch: setStatus } = useBackendRequest();
  const { action } = useHost();
  const t = translator(state.settings.language);
  const [error, setError] = useState<unknown>(null);
  const [endpoint, setEndpoint] = useState(state.settings.endpoint);
  const [changing, setChanging] = useState(false);
  const locked = state.connection === "locked";
  useEffect(() => {
    setEndpoint(state.settings.endpoint);
    setStatus(undefined);
    setError(null);
    if (locked) return;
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
          if (!needsBackendToken(reason))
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
  }, [state.settings.endpoint, locked]);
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
              className="backend-connection backend-setup-connection"
              aria-labelledby="backend-connect-title"
            >
              <div className="backend-connection-heading">
                <span className="backend-connect-icon" aria-hidden>
                  <Cable size={20} />
                </span>
                <h2 id="backend-connect-title">{t("backendConnectTitle")}</h2>
                <span
                  className="backend-connection-state"
                  data-connected={Boolean(status && !error)}
                >
                  {status && !error ? (
                    <Check size={13} aria-hidden />
                  ) : (
                    <Circle size={10} aria-hidden />
                  )}
                  {t(
                    status && !error
                      ? "connected"
                      : error
                        ? "backendNotConnected"
                        : "reconnecting",
                  )}
                </span>
              </div>
              <p className="backend-connection-hint">
                {t("backendConnectHint")}
              </p>
              {editableEndpoint ? (
                <form
                  className="backend-endpoint-form"
                  onSubmit={async (event) => {
                    event.preventDefault();
                    setChanging(true);
                    setError(null);
                    try {
                      await action({ type: "settings.update", endpoint });
                    } catch (reason) {
                      setError(reason);
                    } finally {
                      setChanging(false);
                    }
                  }}
                >
                  <label className="backend-field">
                    <span>{t("endpoint")}</span>
                    <input
                      type="url"
                      inputMode="url"
                      autoCapitalize="none"
                      autoComplete="url"
                      spellCheck={false}
                      aria-label={t("endpoint")}
                      required
                      placeholder="http://127.0.0.1:2333"
                      value={endpoint}
                      onChange={(event) => setEndpoint(event.target.value)}
                    />
                  </label>
                  <button
                    type="submit"
                    className="primary"
                    aria-label={t("connectService")}
                    disabled={changing || !endpoint.trim()}
                  >
                    {t("connect")}
                    <ArrowRight size={14} aria-hidden />
                  </button>
                </form>
              ) : (
                <p className="backend-current-endpoint">
                  {state.settings.endpoint}
                </p>
              )}
              {locked && (
                <BackendUnlock
                  key={state.settings.endpoint}
                  language={state.settings.language}
                />
              )}
              {!locked && error != null && !needsBackendToken(error) && (
                <div role="alert" className="backend-setup-error">
                  <AlertCircle size={17} aria-hidden />
                  <p>{errorText(error, state.settings.language)}</p>
                </div>
              )}
            </section>
            {locked ? null : setup ? (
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
                {!locked && !status && !needsBackendToken(error) && (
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
