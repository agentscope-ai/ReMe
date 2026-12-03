import { createContext, useContext, useState } from "react";
import type { LaunchConfig } from "../../client/src/backend.ts";
import {
  errorText,
  translator,
  UiError,
  type Language,
} from "../../client/src/i18n.ts";
import { useResource } from "./resources.ts";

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
  const [error, setError] = useState<unknown>(null);
  const [pending, setPending] = useState(false);
  return (
    <form
      className="backend-connection"
      onSubmit={async (event) => {
        event.preventDefault();
        const token = draft.trim();
        if (!token || pending) return;
        setPending(true);
        setError(null);
        try {
          await request({ type: "unlock", endpoint, token });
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
          required
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
        />
      </label>
      <button type="submit" className="secondary" disabled={pending}>
        {t("connect")}
      </button>
      {error != null && <p role="alert">{errorText(error, language)}</p>}
    </form>
  );
}
