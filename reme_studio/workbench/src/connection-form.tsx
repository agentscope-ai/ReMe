import { useContext, useEffect, useId, useRef, useState } from "react";
import {
  Cable,
  ChevronDown,
  Cloud,
  Layers3,
  Monitor,
  Server,
} from "lucide-react";
import ContextMenu from "./context-menu.tsx";
import { requiredCredential } from "../../client/src/reme-client.ts";
import { errorText, translator } from "../../client/src/i18n.ts";
import type { StudioState } from "../../client/src/protocol.ts";
import {
  cloudProvider,
  connectionEndpoint,
  connectionMode,
  defaultSettings,
  type ConnectionMode,
} from "../../client/src/settings.ts";
import { useHost } from "./host.ts";
import { WorkspaceLayout } from "./workspace-titlebar.tsx";

export const connectionOptions = {
  local: {
    label: "localService",
    icon: Monitor,
    field: "connectionPort",
    placeholder: "2333",
  },
  modelscope: {
    label: "modelScopeStudio",
    icon: Layers3,
    field: "modelScopeEndpoint",
    placeholder: "https://owner-reme.ms.show",
  },
  huggingface: {
    label: "huggingFaceSpace",
    icon: Cloud,
    field: "huggingFaceEndpoint",
    placeholder: "https://owner-reme.hf.space",
  },
  selfHosted: {
    label: "customService",
    icon: Server,
    field: "endpoint",
    placeholder: "http://192.168.1.20:2333",
  },
} as const satisfies Record<
  ConnectionMode,
  { label: string; icon: typeof Monitor; field: string; placeholder: string }
>;

export default function ConnectionForm({
  state,
  initialSetup = false,
  onClose,
}: {
  state: StudioState;
  initialSetup?: boolean;
  onClose?: () => void;
}) {
  const { endpoint, language } = state.settings;
  const t = translator(language);
  const { action } = useHost();
  const mobile = useContext(WorkspaceLayout)?.mobile;
  const savedMode = state.settings.connectionMode ?? connectionMode(endpoint);
  const [selected, setSelected] = useState<ConnectionMode>();
  const chooseMode =
    state.connection === "unconfigured" ||
    (initialSetup &&
      mobile &&
      !state.settings.connectionMode &&
      endpoint === defaultSettings.endpoint &&
      state.connection !== "locked");
  const mode = selected ?? (chooseMode ? "" : savedMode);
  const [menuAnchor, setMenuAnchor] = useState<HTMLButtonElement | null>(null);
  const triggerId = useId();
  const option = mode ? connectionOptions[mode] : undefined;
  const ModeIcon = option?.icon ?? Cable;
  const initialValue = (kind: ConnectionMode) =>
    kind === "local"
      ? new URL(savedMode === "local" ? endpoint : defaultSettings.endpoint)
          .port || "80"
      : kind === savedMode
        ? endpoint
        : "";
  const [value, setValue] = useState(initialValue(savedMode));
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const form = useRef<HTMLFormElement>(null);
  const provider =
    mode === "modelscope" || mode === "huggingface"
      ? mode
      : mode === "selfHosted"
        ? cloudProvider(value)
        : undefined;
  const sameSite =
    URL.canParse(value) &&
    new URL(value).origin === globalThis.location?.origin;
  const current = mode === savedMode && value === initialValue(savedMode);
  const credentialError = requiredCredential(error);
  const required =
    credentialError ?? (current ? state.credentialRequired : undefined);
  const showPlatform = provider && (!sameSite || required === "platform");
  const message =
    error != null
      ? errorText(error, language)
      : current && required && state.connectionError;
  const feedback = message && (
    <p role="alert" className="action-error">
      {message}
    </p>
  );
  const showToken = mode === "selfHosted" || required === "instance";
  useEffect(() => {
    if (required)
      form.current
        ?.querySelector<HTMLInputElement>(
          required === "instance" ? '[name="token"]' : '[name="platformToken"]',
        )
        ?.focus();
  }, [required]);

  const tokenField = (
    <label className="backend-field">
      <span>
        {t("apiToken")}
        {required !== "instance" && <small>{t("backendOptional")}</small>}
      </span>
      <input
        type="password"
        name="token"
        placeholder={
          current && state.savedCredentials?.apiToken
            ? t("savedCredential")
            : "REME_API_TOKEN"
        }
        autoComplete="off"
      />
    </label>
  );
  return (
    <form
      className="connection-form"
      ref={form}
      onSubmit={async (event) => {
        event.preventDefault();
        if (!mode || busy) return;
        const data = new FormData(event.currentTarget);
        setBusy(true);
        try {
          const platformToken =
            String(data.get("platformToken") || "").trim() || undefined;
          await action({
            type: "connection.connect",
            mode,
            endpoint: connectionEndpoint(
              mode,
              value,
              platformToken ? undefined : globalThis.location?.origin,
            ),
            token: String(data.get("token") || "").trim() || undefined,
            platformToken,
          });
          form.current?.reset();
          setError(null);
          onClose?.();
        } catch (reason) {
          setError(reason);
        } finally {
          setBusy(false);
        }
      }}
    >
      <fieldset disabled={busy}>
        <div className="backend-field">
          <label htmlFor={triggerId}>{t("connectionMode")}</label>
          <button
            id={triggerId}
            type="button"
            className="connection-picker"
            aria-haspopup="menu"
            aria-expanded={Boolean(menuAnchor)}
            aria-describedby={triggerId + "-value"}
            onClick={(event) =>
              setMenuAnchor(menuAnchor ? null : event.currentTarget)
            }
            onKeyDown={(event) => {
              if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                event.preventDefault();
                setMenuAnchor(event.currentTarget);
              }
            }}
          >
            <ModeIcon size={17} strokeWidth={1.7} aria-hidden />
            <span id={triggerId + "-value"}>
              {t(option?.label ?? "selectConnection")}
            </span>
            <ChevronDown size={15} aria-hidden />
          </button>
          {menuAnchor && (
            <ContextMenu
              anchor={menuAnchor}
              choiceLabel={t("connectionMode")}
              onClose={() => setMenuAnchor(null)}
              items={(Object.keys(connectionOptions) as ConnectionMode[]).map(
                (kind) => ({
                  id: kind,
                  label: t(connectionOptions[kind].label),
                  icon: connectionOptions[kind].icon,
                  checked: kind === mode,
                  select: () => {
                    if (kind === mode) return;
                    setSelected(kind);
                    setValue(initialValue(kind));
                    setError(null);
                  },
                }),
              )}
            />
          )}
        </div>
        {mode && option && (
          <>
            <label className="backend-field">
              <span>{t(option.field)}</span>
              <input
                key={mode}
                type={mode === "local" ? "text" : "url"}
                inputMode={mode === "local" ? "numeric" : "url"}
                autoCapitalize="none"
                autoCorrect="off"
                spellCheck={false}
                required
                placeholder={option.placeholder}
                value={value}
                onChange={(event) => {
                  setValue(event.target.value);
                  setError(null);
                }}
              />
            </label>
            {!required && feedback}
            {mode === "local" && (
              <p className="connection-note">
                {mobile ? t("mobileLocalHint") : `http://127.0.0.1:${value}`}
                {state.connection === "unconfigured" && (
                  <>
                    <br />
                    <code>reme start config=setup</code>
                  </>
                )}
              </p>
            )}
            <div className="connection-credentials" key={mode + ":" + value}>
              {showPlatform && (
                <label className="backend-field">
                  <span>
                    {t(
                      provider === "huggingface"
                        ? "huggingFaceToken"
                        : "modelScopeToken",
                    )}
                  </span>
                  <input
                    name="platformToken"
                    type="password"
                    autoComplete="off"
                    placeholder={
                      current && state.savedCredentials?.platformToken
                        ? t("savedCredential")
                        : provider === "huggingface"
                          ? "HF_TOKEN"
                          : "MODELSCOPE_API_KEY"
                    }
                  />
                </label>
              )}
              {required === "platform" && feedback}
              {showToken
                ? tokenField
                : showPlatform && (
                    <details>
                      <summary>{t("extraApiToken")}</summary>
                      {tokenField}
                    </details>
                  )}
              {required === "instance" && feedback}
            </div>
          </>
        )}
        {state.settingsError && (
          <p role="alert" className="action-error">
            {state.settingsError}
          </p>
        )}
        <footer>
          {current && state.settings.connectionMode && (
            <button
              type="button"
              className="secondary"
              disabled={busy || Boolean(state.pending?.streaming)}
              onClick={async () => {
                setBusy(true);
                try {
                  await action({ type: "connection.forget" });
                  setError(null);
                  onClose?.();
                } catch (reason) {
                  setError(reason);
                } finally {
                  setBusy(false);
                }
              }}
            >
              {t("forgetConnection")}
            </button>
          )}
          {onClose && (
            <button type="button" className="secondary" onClick={onClose}>
              {t("cancel")}
            </button>
          )}
          <button
            className="primary"
            type="submit"
            aria-label={t("connectService")}
            disabled={!mode || Boolean(state.pending?.streaming)}
          >
            {t(busy ? "reconnecting" : "connect")}
          </button>
        </footer>
      </fieldset>
    </form>
  );
}
