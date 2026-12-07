import { useEditorBack } from "./back-layers.tsx";
import { remoteConnectionModes } from "../../../client/src/settings.ts";
import SecretInput from "../secret-input.tsx";
import {
  connectionOptions,
  useConnectionForm,
  type ConnectionFormProps,
} from "../connection-form-model.ts";

export default function ConnectionForm(props: ConnectionFormProps) {
  const { onClose, state } = props;
  const {
    id,
    form,
    t,
    language,
    mode,
    value,
    token,
    platformToken,
    existing,
    required,
    showPlatform,
    showApiToken,
    provider,
    message,
    busy,
    submit,
    setToken,
    setPlatformToken,
    select,
    setAddress,
    edited,
    reset,
  } = useConnectionForm(props, false);
  useEditorBack(
    edited || busy,
    edited,
    busy,
    onClose ?? reset,
    Boolean(onClose),
  );
  const feedback = message && (
    <p id={id + "-feedback"} role="alert" className="connection-feedback">
      {message}
    </p>
  );

  return (
    <form
      className="mobile-connection-form"
      ref={form}
      onSubmit={(event) => {
        event.preventDefault();
        void submit();
      }}
    >
      <fieldset disabled={busy}>
        {!existing && (
          <fieldset className="mobile-connection-methods">
            <legend className="connection-method-label">
              {t("connectionMode")}
            </legend>
            <div>
              {remoteConnectionModes.map((kind) => {
                const { icon: Icon, label } = connectionOptions[kind];
                return (
                  <label key={kind}>
                    <input
                      type="radio"
                      name="mode"
                      value={kind}
                      checked={mode === kind}
                      onChange={() => select(kind)}
                    />
                    <Icon size={17} strokeWidth={1.6} aria-hidden />
                    <span>{t(label)}</span>
                  </label>
                );
              })}
            </div>
          </fieldset>
        )}
        {!existing && mode && (
          <label className="mobile-connection-field">
            <span>{t("serviceUrl")}</span>
            <input
              type="url"
              inputMode="url"
              autoCapitalize="none"
              autoCorrect="off"
              spellCheck={false}
              required
              placeholder={connectionOptions[mode].placeholder}
              value={value}
              onChange={(event) => setAddress(event.target.value)}
            />
          </label>
        )}
        {!required && feedback}
        {showPlatform && (
          <div className="mobile-connection-field">
            <label htmlFor={id + "-platform-token"}>
              {t(
                provider === "huggingface"
                  ? "huggingFaceToken"
                  : "modelScopeToken",
              )}
            </label>
            <SecretInput
              id={id + "-platform-token"}
              name="platformToken"
              aria-invalid={required === "platform" || undefined}
              aria-describedby={
                required === "platform" && message
                  ? id + "-feedback"
                  : undefined
              }
              value={platformToken}
              onChange={setPlatformToken}
              language={language}
              configured={existing?.hasPlatformToken}
              placeholder={
                provider === "huggingface" ? "HF_TOKEN" : "MODELSCOPE_API_KEY"
              }
            />
          </div>
        )}
        {required === "platform" && feedback}
        {showApiToken && (
          <div className="mobile-connection-field">
            <label htmlFor={id + "-token"}>
              {t("apiToken")}
              {required !== "instance" && <small>{t("backendOptional")}</small>}
            </label>
            <SecretInput
              id={id + "-token"}
              name="token"
              aria-invalid={required === "instance" || undefined}
              aria-describedby={
                required === "instance" && message
                  ? id + "-feedback"
                  : undefined
              }
              value={token}
              onChange={setToken}
              language={language}
              configured={existing?.hasApiToken}
              placeholder="REME_API_TOKEN"
            />
          </div>
        )}
        {required === "instance" && feedback}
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
                : existing
                  ? "saveConnection"
                  : "connectAndContinue",
            )}
          </button>
        </footer>
      </fieldset>
    </form>
  );
}
