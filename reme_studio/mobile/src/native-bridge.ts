import type { SettingsBackend } from "../../client/src/settings-profile.ts";
import { cloudProvider } from "../../client/src/settings.ts";
import { UiError } from "../../client/src/i18n.ts";
import {
  encodeWave,
  hasAudibleSignal,
  SAMPLE_RATE,
} from "../../client/src/speech.ts";
import type { Recorder } from "../../workbench/src/speech/recorder.ts";
import {
  LocationPermissionError,
  type LocationFix,
  type LocationSource,
} from "../../client/src/location.ts";

type OpenRequest = {
  action: "request.open";
  id: number;
  url: string;
  method: string;
  body: string;
  accept: string;
  apiToken: string;
  platformAuthorization?: string;
  ifMatch: string;
  followRedirects: boolean;
};

declare global {
  interface Window {
    RemeAndroid?: {
      postMessage(message: string): void;
      onmessage: ((event: MessageEvent<string>) => void) | null;
    };
    webkit?: {
      messageHandlers?: {
        remeStudio?: {
          postMessage(message: NativeMessage): Promise<NativeReply>;
          postMessage(
            message: OpenRequest,
          ): Promise<{ status: number; contentType: string }>;
          postMessage(message: {
            action: "request.read";
            id: number;
          }): Promise<string | null>;
          postMessage(message: {
            action: "request.cancel";
            id: number;
          }): Promise<boolean>;
        };
      };
    };
    remeSetWindowInsets?: (
      top: number,
      right: number,
      bottom: number,
      left: number,
      keyboard: boolean,
    ) => void;
  }
}

const android = window.RemeAndroid;
const ios = window.webkit?.messageHandlers?.remeStudio;
type SettingsMessage =
  | { action: "settings.read" }
  | { action: "settings.replace"; previous: string | null; value: string }
  | {
      action: "settings.seal" | "settings.open";
      endpoint: string;
      field: string;
      value: string;
    };
type NativeMessage =
  | { action: "back.state"; state: string; revision: number }
  | { action: "location.sample"; prompt: boolean }
  | { action: "location.cancel" }
  | SettingsMessage
  | { action: "openExternal" | "theme" | "network.access"; value: string }
  | {
      action:
        | "recording.start"
        | "recording.stop"
        | "recording.progress"
        | "recording.cancel";
    };
type NativeReply = {
  success: boolean;
  value?: string | null;
  replaced?: boolean;
  status?: number;
  contentType?: string;
  chunk?: string | null;
  cancelled?: boolean;
  denied?: boolean;
  audio?: string;
  seconds?: number;
  level?: number;
  fix?: LocationFix;
};
let nextRequest = 0;
const replies = new Map<number, (reply: NativeReply) => void>();
if (android) {
  android.onmessage = ({ data }) => {
    const reply = JSON.parse(data) as NativeReply & { id: number };
    replies.get(reply.id)?.(reply);
  };
}

function decodeBase64(encoded: string): Uint8Array<ArrayBuffer> {
  return Uint8Array.from(atob(encoded), (char) => char.charCodeAt(0));
}

export const mobileFetch: typeof fetch | undefined =
  (ios || android) &&
  (async (url, init) => {
    if (
      typeof url !== "string" ||
      (init?.body != null && typeof init.body !== "string")
    )
      throw new TypeError("Expected a ReMe URL and optional JSON body");
    if (!ios && !cloudProvider(url)) return fetch(url, init);
    const signal = init?.signal;
    signal?.throwIfAborted();
    const id = nextRequest++;
    let stream: ReadableStreamDefaultController<Uint8Array> | undefined;
    const cleanup = () => signal?.removeEventListener("abort", abort);
    const cancel = () => {
      cleanup();
      if (ios)
        void ios.postMessage({ action: "request.cancel", id }).catch(() => {});
      else void sendAndroid({ action: "request.cancel", requestId: id });
    };
    const abort = () => {
      cancel();
      stream?.error(signal?.reason);
    };
    signal?.addEventListener("abort", abort, { once: true });
    try {
      const incoming = new Headers(init?.headers);
      const open: OpenRequest = {
        action: "request.open",
        id,
        url,
        method: init?.method ?? "GET",
        body: init?.body ?? "",
        accept: incoming.get("accept") ?? "",
        apiToken: incoming.get("x-reme-api-token") ?? "",
        ...(cloudProvider(url) && {
          platformAuthorization: incoming.get("authorization") ?? "",
        }),
        ifMatch: incoming.get("if-match") ?? "",
        followRedirects: !init?.redirect || init.redirect === "follow",
      };
      const opened = ios
        ? await ios.postMessage(open)
        : await sendAndroid({ ...open, requestId: id });
      const { status, contentType } = opened;
      if (!status) throw new TypeError("Native request failed");
      signal?.throwIfAborted();
      if (
        status >= 300 &&
        status < 400 &&
        status !== 304 &&
        init?.redirect === "error"
      )
        throw new TypeError("Unexpected redirect from ReMe");
      const headers = contentType ? { "Content-Type": contentType } : undefined;
      if (status === 204 || status === 205 || status === 304) {
        cancel();
        return new Response(null, { status, headers });
      }
      const body = new ReadableStream<Uint8Array>(
        {
          start(controller) {
            stream = controller;
          },
          async pull(controller) {
            try {
              const chunk = ios
                ? await ios.postMessage({ action: "request.read", id })
                : (await sendAndroid({ action: "request.read", requestId: id }))
                    .chunk;
              if (chunk === undefined)
                throw new TypeError("Native response read failed");
              signal?.throwIfAborted();
              if (chunk === null) {
                cleanup();
                controller.close();
              } else controller.enqueue(decodeBase64(chunk));
            } catch (error) {
              cancel();
              throw error;
            }
          },
          cancel,
        },
        { highWaterMark: 0 },
      );
      return new Response(body, { status, headers });
    } catch (error) {
      cancel();
      signal?.throwIfAborted();
      throw error;
    }
  });

async function openAndroidRecorder(
  signal: AbortSignal,
  progress: (seconds: number, level: number) => void,
): Promise<Recorder> {
  signal.throwIfAborted();
  let polling: ReturnType<typeof setInterval> | undefined;
  let closed = false;
  const dispose = () => {
    closed = true;
    clearInterval(polling);
    signal.removeEventListener("abort", cancel);
  };
  const cancel = () => {
    if (closed) return;
    dispose();
    void nativeRequest({ action: "recording.cancel" });
  };
  signal.addEventListener("abort", cancel, { once: true });
  const response = await nativeRequest({ action: "recording.start" });
  signal.throwIfAborted();
  if (!response.success) {
    cancel();
    throw new UiError(
      response.cancelled
        ? "speechCancelled"
        : response.denied
          ? "speechMicDenied"
          : "speechMicFailed",
    );
  }
  polling = setInterval(async () => {
    const state = await nativeRequest({ action: "recording.progress" });
    if (!closed && state.success)
      progress(state.seconds ?? 0, state.level ?? 0);
  }, 100);
  return {
    cancel,
    async stop() {
      dispose();
      const stop = await nativeRequest({ action: "recording.stop" });
      signal.throwIfAborted();
      if (!stop.success || typeof stop.audio !== "string")
        throw new UiError("speechMicFailed");
      const bytes = decodeBase64(stop.audio);
      const view = new DataView(bytes.buffer);
      const pcm = new Int16Array(bytes.length / 2);
      for (let index = 0; index < pcm.length; index++)
        pcm[index] = view.getInt16(index * 2, true);
      return {
        audio: encodeWave(pcm),
        duration: (pcm.length * 1000) / SAMPLE_RATE,
        audible: hasAudibleSignal(pcm),
      };
    },
  };
}

export function nativeRequest(message: NativeMessage): Promise<NativeReply> {
  if (ios) return ios.postMessage(message).catch(() => ({ success: false }));
  return sendAndroid(message);
}

function sendAndroid(
  message: NativeMessage | { action: string; requestId: number },
): Promise<NativeReply> {
  if (!android) return Promise.resolve({ success: false });
  return new Promise((resolve) => {
    const id = nextRequest++;
    const timeout = setTimeout(() => {
      replies.delete(id);
      resolve({ success: false });
    }, 60_000);
    replies.set(id, (reply) => {
      clearTimeout(timeout);
      replies.delete(id);
      resolve(reply);
    });
    android.postMessage(JSON.stringify({ ...message, id }));
  });
}

async function settingsRequest(message: SettingsMessage) {
  const reply = await nativeRequest(message);
  if (!reply.success) throw new UiError("nativeSettingsFailed");
  return reply;
}
export const nativeSettings: SettingsBackend = {
  async read() {
    const { value } = await settingsRequest({ action: "settings.read" });
    if (value !== null && typeof value !== "string")
      throw new UiError("nativeSettingsFailed");
    return value;
  },
  async replace(previous, value) {
    const { replaced } = await settingsRequest({
      action: "settings.replace",
      previous,
      value,
    });
    if (typeof replaced !== "boolean")
      throw new UiError("nativeSettingsFailed");
    return replaced;
  },
  seal: (endpoint, field, value) =>
    settingsSecret("settings.seal", endpoint, field, value),
  open: (endpoint, field, value) =>
    settingsSecret("settings.open", endpoint, field, value),
};

async function settingsSecret(
  action: "settings.open" | "settings.seal",
  endpoint: string,
  field: string,
  value: string,
) {
  const reply = await settingsRequest({ action, endpoint, field, value });
  if (typeof reply.value !== "string" || !reply.value)
    throw new UiError("nativeSettingsFailed");
  return reply.value;
}

export const platform = ios ? "ios" : "android";
export const nativeLocation: LocationSource | undefined =
  ios || android
    ? {
        platform,
        async sample(signal, prompt) {
          signal.throwIfAborted();
          const cancel = () =>
            void nativeRequest({ action: "location.cancel" }).catch(() => {});
          signal.addEventListener("abort", cancel, { once: true });
          try {
            const result = await nativeRequest({
              action: "location.sample",
              prompt,
            });
            signal.throwIfAborted();
            if (result.denied) throw new LocationPermissionError();
            if (!result.success || !result.fix)
              throw new Error("Location is unavailable");
            return result.fix;
          } finally {
            signal.removeEventListener("abort", cancel);
          }
        },
      }
    : undefined;
export const requestLocalNetwork = android
  ? async (url: string) => {
      const reply = await nativeRequest({
        action: "network.access",
        value: url,
      });
      if (!reply.success) throw new UiError("localNetworkDenied");
    }
  : undefined;
export const openNativeRecorder = android ? openAndroidRecorder : undefined;
if (android) {
  const root = document.documentElement;
  root.dataset.androidInsets = "pending";
  window.remeSetWindowInsets = (top, right, bottom, left, keyboard) => {
    root.style.setProperty("--mobile-safe-top", `${top}px`);
    root.style.setProperty("--mobile-safe-right", `${right}px`);
    root.style.setProperty("--mobile-safe-bottom", `${bottom}px`);
    root.style.setProperty("--mobile-safe-left", `${left}px`);
    root.dataset.keyboard = String(keyboard);
    root.dataset.androidInsets = "ready";
  };
}
