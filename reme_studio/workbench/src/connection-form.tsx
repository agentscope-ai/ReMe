import { useEditorBack } from "./mobile/back-layers.tsx";
import { useContext, useEffect, useId, useRef, useState } from "react";
import { Cloud, Layers3, Monitor, Server } from "lucide-react";
import SecretInput from "./secret-input.tsx";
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
  endpoint,
  onClose,
  onDuplicate,
}: {
  state: StudioState;
  endpoint?: string;
  onClose?: () => void;
  onDuplicate: (endpoint: string) => void;
}) {
  const { language } = state.settings;
  const t = translator(language);
  const { action } = useHost();
  const mobile = useContext(WorkspaceLayout)?.mobile;
  const existing = endpoint ? state.connections[endpoint] : undefined;
  const lockedDefault =
    !endpoint &&
    !state.settings.connectionMode &&
    state.connection === "locked";
  const defaultAddress =
    endpoint ?? (lockedDefault ? state.settings.endpoint : undefined);
  const initialMode = lockedDefault
    ? connectionMode(state.settings.endpoint)
    : undefined;
  const [selected, setSelected] = useState<ConnectionMode | undefined>(
    initialMode,
  );
  const mode = existing?.mode ?? selected;
  const triggerId = useId();
  const option = mode ? connectionOptions[mode] : undefined;
  const initialValue = (kind?: ConnectionMode) =>
    kind === "local"
      ? new URL(defaultAddress ?? defaultSettings.endpoint).port || "80"
      : (defaultAddress ?? "");
  const [value, setValue] = useState(initialValue(mode));
  const [token, setToken] = useState("");
  const [platformToken, setPlatformToken] = useState("");
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const form = useRef<HTMLFormElement>(null);
  const [name, setName] = useState(existing?.name ?? "");
  const clearSecrets = () => {
    setToken("");
    setPlatformToken("");
  };
  const changeTarget = (kind: ConnectionMode, address: string) => {
    setSelected(kind);
    setValue(address);
    clearSecrets();
    setError(null);
  };
  const edited = !!(
    name !== (existing?.name ?? "") ||
    token ||
    platformToken ||
    selected !== initialMode ||
    value !== initialValue(mode)
  );
  useEditorBack(
    edited || busy,
    edited,
    busy,
    () => {
      if (onClose) onClose();
      else {
        setSelected(initialMode);
        setValue(initialValue(initialMode));
        setName(existing?.name ?? "");
        clearSecrets();
      }
    },
    !!onClose,
  );
  const provider =
    mode === "modelscope" || mode === "huggingface"
      ? mode
      : mode === "selfHosted"
        ? cloudProvider(value)
        : undefined;
  const sameSite =
    URL.canParse(value) &&
    new URL(value).origin === globalThis.location?.origin;
  const current =
    endpoint === state.settings.endpoint ||
    (lockedDefault &&
      selected === connectionMode(state.settings.endpoint) &&
      value === initialValue(selected));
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
  const showToken =
    !showPlatform || required === "instance" || existing?.hasApiToken;
  useEffect(() => {
    if (required)
      form.current
        ?.querySelector<HTMLInputElement>(
          required === "instance" ? '[name="token"]' : '[name="platformToken"]',
        )
        ?.focus();
  }, [required]);

  const tokenField = (
    <div className="backend-field">
      <label htmlFor={triggerId + "-token"}>
        {t("apiToken")}
        {required !== "instance" && <small>{t("backendOptional")}</small>}
      </label>
      <SecretInput
        id={triggerId + "-token"}
        name="token"
        value={token}
        onChange={setToken}
        language={language}
        configured={existing?.hasApiToken}
        placeholder="REME_API_TOKEN"
      />
    </div>
  );
  return (
    <form
      className="connection-form"
      ref={form}
      onReset={clearSecrets}
      onSubmit={async (event) => {
        event.preventDefault();
        if (!mode || busy) return;
        const data = new FormData(event.currentTarget);
        setBusy(true);
        try {
          const platformCredential =
            (showPlatform && platformToken.trim()) || undefined;
          const address =
            endpoint ??
            connectionEndpoint(
              mode,
              value,
              platformCredential ? undefined : globalThis.location?.origin,
            );
          if (!existing && state.connections[address]) {
            onDuplicate(address);
            return;
          }
          await action({
            type: existing ? "connection.edit" : "connection.add",
            mode,
            endpoint: address,
            name: String(data.get("name") ?? "").trim(),
            token: token.trim() || undefined,
            platformToken: platformCredential,
          });
          form.current?.reset();
          setName("");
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
        {!existing && (
          <fieldset className="connection-methods">
            <legend>{t("connectionMode")}</legend>
            <div>
              {(
                ["local", "selfHosted", "modelscope", "huggingface"] as const
              ).map((kind) => {
                const { icon: Icon, label } = connectionOptions[kind];
                return (
                  <label key={kind}>
                    <input
                      type="radio"
                      name="mode"
                      aria-label={t(label)}
                      value={kind}
                      checked={mode === kind}
                      onChange={() => changeTarget(kind, initialValue(kind))}
                    />
                    <Icon size={18} strokeWidth={1.6} aria-hidden />
                    <span>
                      {kind === "modelscope"
                        ? "ModelScope"
                        : kind === "huggingface"
                          ? "Hugging Face"
                          : t(label)}
                    </span>
                  </label>
                );
              })}
            </div>
          </fieldset>
        )}
        {mode && option && (
          <>
            {!existing && (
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
                  onChange={(event) => changeTarget(mode, event.target.value)}
                />
              </label>
            )}
            <label className="backend-field">
              <span>
                {t("connectionName")} <small>{t("backendOptional")}</small>
              </span>
              <input
                name="name"
                value={name}
                onChange={(event) => setName(event.target.value)}
                autoComplete="off"
              />
            </label>
            {!required && feedback}
            {!existing && mode === "local" && (
              <p className="connection-note">
                {mobile ? t("mobileLocalHint") : `http://127.0.0.1:${value}`}
                {!mobile && state.connection === "unconfigured" && (
                  <>
                    <br />
                    <code>reme start config=setup</code>
                  </>
                )}
              </p>
            )}
            <div className="connection-credentials" key={mode + ":" + value}>
              {showPlatform && (
                <div className="backend-field">
                  <label htmlFor={triggerId + "-platform-token"}>
                    {t(
                      provider === "huggingface"
                        ? "huggingFaceToken"
                        : "modelScopeToken",
                    )}
                  </label>
                  <SecretInput
                    id={triggerId + "-platform-token"}
                    name="platformToken"
                    value={platformToken}
                    onChange={setPlatformToken}
                    language={language}
                    configured={existing?.hasPlatformToken}
                    placeholder={
                      provider === "huggingface"
                        ? "HF_TOKEN"
                        : "MODELSCOPE_API_KEY"
                    }
                  />
                </div>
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
        {onClose && state.settingsError && (
          <p role="alert" className="action-error">
            {state.settingsError}
          </p>
        )}
        <footer>
          {onClose && (
            <button type="button" className="secondary" onClick={onClose}>
              {t("cancel")}
            </button>
          )}
          <button className="primary" type="submit" disabled={!mode}>
            {t(
              busy
                ? "savingConnection"
                : existing || state.settings.connectionMode
                  ? "saveConnection"
                  : "saveAndConnect",
            )}
          </button>
        </footer>
      </fieldset>
    </form>
  );
}
