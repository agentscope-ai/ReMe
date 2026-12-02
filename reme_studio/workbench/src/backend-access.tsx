import { createContext, useContext, useState } from "react";
import type { LaunchConfig } from "../../client/src/backend.ts";
import {
  errorText,
  translator,
  UiError,
  type Language,
} from "../../client/src/i18n.ts";
import { useResource } from "./resources.ts";

import { cloudProvider } from "../../client/src/settings.ts";

export const BackendAccess = createContext({
  endpoint: "",
  launch: undefined as LaunchConfig | undefined,
  setLaunch: (_launch: LaunchConfig | undefined) => {},
});

export function needsBackendToken(error: unknown) {
  return error instanceof UiError && error.key === "apiTokenRequired";
}

export function useBackendRequest() {
  return { ...useContext(BackendAccess), request: useResource() };
}

export function BackendUnlock({ language }: { language: Language }) {
  const { endpoint } = useContext(BackendAccess);
  const request = useResource();
  const t = translator(language);
  const [draft, setDraft] = useState("");
  const [platformToken, setPlatformToken] = useState("");
  const provider =
    endpoint === window.location.origin ? undefined : cloudProvider(endpoint);
  const [error, setError] = useState<unknown>(null);
  const [pending, setPending] = useState(false);
  return (
    <form
      className="backend-connection"
      onSubmit={async (event) => {
        event.preventDefault();
        const token = draft.trim();
        if (pending || !(token || (provider && platformToken.trim()))) return;
        setPending(true);
        setError(null);
        try {
          await request({
            type: "unlock",
            endpoint,
            token,
            ...(provider && { platformToken }),
          });
          setPlatformToken("");
          setDraft("");
        } catch (reason) {
          setError(reason);
        } finally {
          setPending(false);
        }
      }}
    >
      <label className="backend-field">
        <span>{t("apiToken")}</span>
        <input
          type="password"
          autoComplete="off"
          required={!provider || !platformToken.trim()}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
        />
      </label>
      {provider && (
        <label className="backend-field">
          <span>
            {t(
              provider === "huggingface"
                ? "huggingFaceToken"
                : "modelScopeToken",
            )}
          </span>
          <input
            type="password"
            autoComplete="off"
            value={platformToken}
            onChange={(event) => setPlatformToken(event.target.value)}
          />
        </label>
      )}
      <button type="submit" className="secondary" disabled={pending}>
        {t("connect")}
      </button>
      {error != null && <p role="alert">{errorText(error, language)}</p>}
    </form>
  );
}
