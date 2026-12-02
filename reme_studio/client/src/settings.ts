import { defaultLanguage, UiError } from "./i18n.ts";
import type { Presentation, Settings } from "./protocol.ts";

export interface ClientStorage {
  readApiToken?(endpoint: string): string;
  saveApiToken?(endpoint: string, token: string): void;
  settings: Settings;
  scope(endpoint: string, workspace: string): string;
  presentation(key: string): Presentation;
  changed(): void;
  flush(): Promise<void>;
}

export const defaultSettings: Settings = {
  language: defaultLanguage,
  theme: "system",
  transparentBackground: false,
  endpoint: "http://127.0.0.1:2333",
  scale: 1,
  activityLevel: "normal",
  sleepMinutes: 15,
  quietUntil: 0,
  notifications: false,
  voiceAutoSend: true,
  voiceEnabled: true,
  voiceReplies: true,
  voiceReminders: false,
  voiceVolume: 0.8,
};

export function normalizeEndpoint(value: string): string {
  let url: URL;
  try {
    url = new URL(value.trim());
  } catch {
    throw new UiError("invalidEndpoint");
  }
  if (
    !["http:", "https:"].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash
  ) {
    throw new UiError("invalidEndpoint");
  }
  return url.toString().replace(/\/+$/, "");
}

export type ConnectionMode = "local" | "custom" | "modelscope" | "huggingface";

export function connectionMode(endpoint: string): ConnectionMode {
  if (!URL.canParse(endpoint)) return "custom";
  const url = new URL(endpoint);
  if (url.href !== url.origin + "/") return "custom";
  if (url.protocol === "http:" && url.hostname === "127.0.0.1") return "local";
  return cloudProvider(endpoint) ?? "custom";
}

export function connectionEndpoint(
  mode: ConnectionMode,
  value: string,
): string {
  if (mode === "local") {
    if (!/^\d+$/.test(value) || Number(value) < 1 || Number(value) > 65535)
      throw new UiError("invalidPort");
    return normalizeEndpoint(`http://127.0.0.1:${Number(value)}`);
  }
  const endpoint = normalizeEndpoint(value);
  if (mode !== "custom" && connectionMode(endpoint) !== mode)
    throw new UiError(
      mode === "modelscope"
        ? "modelScopeEndpointHint"
        : "huggingFaceEndpointHint",
    );
  return endpoint;
}

/** Recognize the HTTPS application domains on which the client may use a platform token. */
export function cloudProvider(
  value: string,
): "modelscope" | "huggingface" | undefined {
  try {
    const url = new URL(value);
    if (url.protocol !== "https:" || url.port || url.username || url.password)
      return undefined;
    if (
      /^studio-[a-z0-9-]+\.api-inference\.modelscope\.net$/.test(url.hostname)
    )
      return "modelscope";
    if (/^[a-z0-9-]+\.hf\.space$/.test(url.hostname)) return "huggingface";
  } catch {
    // Incomplete addresses are also passed here while the user edits settings.
  }
  return undefined;
}
