import { defaultLanguage, UiError } from "./i18n.ts";
import type { Presentation, Settings } from "./protocol.ts";

export interface ClientStorage {
  readonly profile: import("./settings-profile.ts").SettingsProfile;
  readonly settings: Settings;
  load(): Promise<void>;
  scope(endpoint: string, workspace: string): string;
  presentation(key: string): Presentation;
  changed(): void;
  flush(): Promise<void>;
}

export const defaultSettings: Settings = {
  language: defaultLanguage,
  theme: "system",
  transparentBackground: false,
  companionVisible: true,
  endpoint: "http://127.0.0.1:2333",
  scale: 1,
  activityLevel: "normal",
  sleepMinutes: 15,
  quietUntil: 0,
  notifications: false,
  companionReminders: true,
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

export const remoteConnectionModes = [
  "modelscope",
  "huggingface",
  "selfHosted",
] as const;

export type ConnectionMode = "local" | (typeof remoteConnectionModes)[number];

const modelScopeWebHost = /^([a-z0-9-]+)\.ms\.show$/;

export function connectionMode(endpoint: string): ConnectionMode {
  if (!URL.canParse(endpoint)) return "selfHosted";
  const url = new URL(endpoint);
  if (url.href !== url.origin + "/") return "selfHosted";
  if (url.protocol === "http:" && url.hostname === "127.0.0.1") return "local";
  if (
    url.protocol === "https:" &&
    !url.port &&
    modelScopeWebHost.test(url.hostname)
  )
    return "modelscope";
  return cloudProvider(endpoint) ?? "selfHosted";
}

export function connectionName(endpoint: string): string {
  const { host } = new URL(endpoint);
  return (
    /^studio-(.+)\.api-inference\.modelscope\.net$/.exec(host)?.[1] ??
    /^(.+)\.(?:ms\.show|hf\.space)$/.exec(host)?.[1] ??
    host
  );
}

export function connectionEndpoint(
  mode: ConnectionMode,
  value: string,
  browserOrigin?: string,
): string {
  if (mode === "local") {
    if (!/^\d+$/.test(value) || Number(value) < 1 || Number(value) > 65535)
      throw new UiError("invalidPort");
    return normalizeEndpoint(`http://127.0.0.1:${Number(value)}`);
  }
  const endpoint = normalizeEndpoint(value);
  if (mode !== "selfHosted" && connectionMode(endpoint) !== mode)
    throw new UiError(
      mode === "modelscope"
        ? "modelScopeEndpointHint"
        : "huggingFaceEndpointHint",
    );
  if (mode === "modelscope" && endpoint !== browserOrigin) {
    const webHost = modelScopeWebHost.exec(new URL(endpoint).hostname);
    if (webHost)
      return `https://studio-${webHost[1]}.api-inference.modelscope.net`;
  }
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
