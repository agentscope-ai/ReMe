import { useEffect, useId, useRef, useState } from "react";
import { Cloud, Layers3, Monitor, Server } from "lucide-react";
import { errorText, translator } from "../../client/src/i18n.ts";
import type { StudioState } from "../../client/src/protocol.ts";
import { requiredCredential } from "../../client/src/reme-client.ts";
import {
  cloudProvider,
  connectionEndpoint,
  connectionMode,
  type ConnectionMode,
} from "../../client/src/settings.ts";
import { useHost } from "./host.ts";

export const connectionOptions = {
  local: { label: "localService", icon: Monitor, placeholder: "" },
  modelscope: {
    label: "modelScope",
    icon: Layers3,
    placeholder: "https://owner-reme.ms.show",
  },
  huggingface: {
    label: "huggingFace",
    icon: Cloud,
    placeholder: "https://owner-reme.hf.space",
  },
  selfHosted: {
    label: "customService",
    icon: Server,
    placeholder: "http://192.168.1.20:2333",
  },
} as const;

export type ConnectionFormProps = {
  state: StudioState;
  endpoint?: string;
  onClose?: () => void;
  onDuplicate: (endpoint: string) => void;
};

export function useConnectionForm(
  { state, endpoint, onClose, onDuplicate }: ConnectionFormProps,
  focusCredential = true,
) {
  const { action } = useHost();
  const { language } = state.settings;
  const t = translator(language);
  const existing = endpoint ? state.connections[endpoint] : undefined;
  const lockedDefault =
    !endpoint &&
    !state.settings.connectionMode &&
    state.connection === "locked";
  const inferredMode = lockedDefault
    ? connectionMode(state.settings.endpoint)
    : undefined;
  const initialMode = inferredMode === "local" ? "selfHosted" : inferredMode;
  const initialValue = lockedDefault ? state.settings.endpoint : "";
  const [selected, setSelected] = useState<ConnectionMode | undefined>(
    initialMode,
  );
  const [value, setValue] = useState(initialValue);
  const [token, setToken] = useState("");
  const [platformToken, setPlatformToken] = useState("");
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const form = useRef<HTMLFormElement>(null);
  const id = useId();
  const mode = existing?.mode ?? selected;
  const address = endpoint ?? value;
  const provider =
    mode === "modelscope" || mode === "huggingface"
      ? mode
      : cloudProvider(address);
  const sameSite =
    URL.canParse(address) &&
    new URL(address).origin === globalThis.location?.origin;
  const current =
    endpoint === state.settings.endpoint ||
    (lockedDefault && selected === initialMode && value === initialValue);
  const required =
    requiredCredential(error) ??
    (current ? state.credentialRequired : undefined);
  const showPlatform = Boolean(
    provider && (!sameSite || required === "platform"),
  );
  const showApiToken =
    Boolean(mode) &&
    (!provider || required === "instance" || Boolean(existing?.hasApiToken));
  const message =
    error != null
      ? errorText(error, language)
      : current && required
        ? state.connectionError
        : undefined;

  function changeTarget(kind: ConnectionMode | undefined, next: string) {
    setSelected(kind);
    setValue(next);
    setToken("");
    setPlatformToken("");
    setError(undefined);
  }

  useEffect(() => {
    if (focusCredential && required && !busy)
      form.current
        ?.querySelector<HTMLInputElement>(
          required === "instance" ? '[name="token"]' : '[name="platformToken"]',
        )
        ?.focus({ preventScroll: true });
  }, [required, busy, focusCredential]);

  async function submit() {
    if (!mode || busy) return;
    setBusy(true);
    try {
      const platformCredential =
        (showPlatform && platformToken.trim()) || undefined;
      const target =
        endpoint ??
        connectionEndpoint(
          mode,
          value,
          platformCredential ? undefined : globalThis.location?.origin,
        );
      if (!existing && state.connections[target]) {
        onDuplicate(target);
        return;
      }
      await action({
        type: existing ? "connection.edit" : "connection.add",
        activate: !existing,
        mode,
        endpoint: target,
        token: token.trim() || undefined,
        platformToken: platformCredential,
      });
      changeTarget(initialMode, initialValue);
      onClose?.();
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  }

  return {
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
    select: (kind: ConnectionMode) =>
      changeTarget(kind, kind === initialMode ? initialValue : ""),
    setAddress: (next: string) => changeTarget(mode, next),
    edited: Boolean(
      token ||
      platformToken ||
      selected !== initialMode ||
      value !== initialValue,
    ),
    reset: () => changeTarget(initialMode, initialValue),
  };
}
