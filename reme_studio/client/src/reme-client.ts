import {
  cloudProvider,
  connectionMode,
  normalizeEndpoint,
} from "./settings.ts";
import { UiError } from "./i18n.ts";
import { readStream } from "./stream.ts";
import type { JobResponse, StreamChunk } from "./protocol.ts";
import type { BackendRequest, LaunchConfig, LaunchInput } from "./backend.ts";

export function requiredCredential(error: unknown) {
  if (error instanceof UiError) {
    if (error.key === "unreadableCredential")
      return error.values.field === "platformToken" ? "platform" : "instance";
    if (error.key === "apiTokenRequired") return "instance";
    if (error.key === "cloudSpaceAccess") return "platform";
  }
}

export class JobError extends Error {
  constructor(
    message: string,
    readonly code: string,
  ) {
    super(message);
    this.name = "JobError";
  }
}

export class ReMeClient {
  constructor(
    readonly endpoint: string,
    private readonly fetchRequest: typeof fetch = (...args) =>
      globalThis.fetch(...args),
    private readonly token = "",
    private readonly onUnauthorized?: (error: UiError) => void,
    private readonly platformToken = "",
  ) {}

  private async post(
    job: string,
    body: object,
    signal: AbortSignal,
    headers = new Headers(),
  ): Promise<Response> {
    headers.set("Content-Type", "application/json");
    if (this.token) headers.set("X-ReMe-API-Token", this.token);
    if (this.platformToken && cloudProvider(this.endpoint)) {
      headers.set("Authorization", `Bearer ${this.platformToken}`);
    }
    const response = await this.fetchRequest(`${this.endpoint}/${job}`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal,
      redirect: "error",
    }).catch((error) => {
      if (!signal.aborted && headers.get("Accept") === "text/event-stream")
        throw new UiError("streamInterrupted");
      throw error;
    });
    // A private gateway may conceal its existence until the client supplies a platform token.
    const mode = connectionMode(this.endpoint);
    const hosted = mode === "modelscope" || mode === "huggingface";
    const hiddenSpace =
      hosted && job === "service_info" && [403, 404].includes(response.status);
    if (response.status === 401 || hiddenSpace) {
      const gateway = await response.json().catch(() => null);
      // ModelScope can remove the gateway route or its backing function during a restart.
      if (
        mode === "modelscope" &&
        response.status === 404 &&
        this.platformToken &&
        (gateway?.ErrorCode === "DomainNameNotFound" ||
          gateway?.Code === "FunctionNotFound")
      ) {
        throw new UiError("httpError", { job, status: response.status });
      }
      const detail = gateway?.detail;
      if (
        response.status === 403 &&
        [
          "Untrusted Host for tokenless API access",
          "Cross-origin API request",
          "A private Space is required",
        ].includes(detail)
      ) {
        throw new Error(detail);
      }
      const instance =
        !hosted ||
        (response.status === 401 &&
          (response.headers.get("WWW-Authenticate")?.startsWith("ReMe ") ||
            detail === "ReMe API token required"));
      await response.body?.cancel().catch(() => {});
      const error = new UiError(
        instance ? "apiTokenRequired" : "cloudSpaceAccess",
      );
      this.onUnauthorized?.(error);
      throw error;
    }
    return response;
  }

  async call<T>(
    job: string,
    body: object,
    signal: AbortSignal,
    options: { timeoutMs?: number; maxBytes?: number } = {},
  ): Promise<T> {
    return (await this.request<T>(job, body, signal, options)).answer;
  }

  async request<T>(
    job: string,
    body: object,
    signal: AbortSignal,
    options: { timeoutMs?: number; maxBytes?: number } = {},
  ): Promise<JobResponse<T>> {
    const response = await this.post(
      job,
      body,
      AbortSignal.any([
        signal,
        AbortSignal.timeout(options.timeoutMs ?? 60_000),
      ]),
    );
    if (!response.ok) {
      await response.body?.cancel().catch(() => {});
      throw new UiError("httpError", { job, status: response.status });
    }
    let payload: JobResponse<T>;
    if (options.maxBytes && response.body) {
      const reader = response.body.getReader();
      const chunks: Uint8Array[] = [];
      let size = 0;
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          size += value.byteLength;
          if (size > options.maxBytes) throw new UiError("responseTooLarge");
          chunks.push(value);
        }
        const decoder = new TextDecoder();
        const json = chunks
          .map((chunk) => decoder.decode(chunk, { stream: true }))
          .join("");
        payload = JSON.parse(json + decoder.decode());
      } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
      }
    } else payload = await response.json();
    if (payload?.success !== true) {
      const fileError = payload?.metadata?.file_system as
        { error?: { code?: string } } | undefined;
      const code = payload?.metadata?.code ?? fileError?.error?.code;
      if ((job === "save_file" || job === "write") && code === "file_conflict")
        throw new UiError("documentConflict");
      if (typeof code === "string" && typeof payload?.answer === "string")
        throw new JobError(payload.answer, code);
      throw typeof payload?.answer === "string"
        ? new Error(payload.answer)
        : new UiError("jobFailed", { job });
    }
    return { ...payload, metadata: payload.metadata ?? {} };
  }

  async manage(request: BackendRequest, signal: AbortSignal): Promise<unknown> {
    const { action } = request;
    if (
      !["get_launch_config", "restart_service", "health_check"].includes(action)
    )
      throw new UiError("invalidWorkspaceRequest");
    const headers = new Headers();
    if ("runId" in request) headers.set("If-Match", request.runId);
    const timeout = AbortSignal.any([
      signal,
      AbortSignal.timeout(action === "health_check" ? 4000 : 130_000),
    ]);
    if (action === "health_check") {
      const target = normalizeEndpoint(request.endpoint);
      if (
        target === this.endpoint &&
        this.platformToken &&
        cloudProvider(target)
      )
        headers.set("Authorization", `Bearer ${this.platformToken}`);
      const response = await this.fetchRequest(`${target}/health_check`, {
        headers,
        signal: timeout,
        credentials: target === this.endpoint ? "same-origin" : "omit",
        redirect: "error",
      });
      if (!response.ok) {
        await response.body?.cancel();
        return false;
      }
      return (await response.json()).run_id === request.runId;
    }
    if (action === "get_launch_config") {
      const { launch_config } = await this.call<{
        launch_config: (LaunchInput & LaunchConfig["metadata"]) | null;
      }>("service_info", { fields: ["launch_config"] }, timeout);
      if (!launch_config) throw new UiError("invalidReMeService");
      const { cli_args, env, ...metadata } = launch_config;
      return { answer: { cli_args, env }, metadata } satisfies LaunchConfig;
    }
    const response = await this.post(
      action,
      request.settings,
      timeout,
      headers,
    );
    const payload = await response.json().catch(() => null);
    if (!response.ok)
      throw typeof payload?.detail === "string"
        ? new Error(payload.detail)
        : new UiError("httpError", { job: action, status: response.status });
    if (payload?.success !== true)
      throw new UiError("jobFailed", { job: action });
    return payload;
  }

  async stream(
    job: "watch_agent_session" | "watch_proactive_overview" | "ask_agent",
    body: object,
    signal: AbortSignal,
    onChunk: (chunk: StreamChunk) => void,
  ): Promise<void> {
    const idle = new AbortController();
    const joined = AbortSignal.any([signal, idle.signal]);
    let timer: ReturnType<typeof setTimeout> | undefined;
    const touch = () => {
      clearTimeout(timer);
      timer = setTimeout(
        () => idle.abort(new UiError("idleConnection")),
        60_000,
      );
    };
    touch();
    try {
      const response = await this.post(
        job,
        body,
        joined,
        new Headers({ Accept: "text/event-stream" }),
      );
      if (!response.ok || !response.body) {
        await response.body?.cancel().catch(() => {});
        throw new UiError("httpError", { job, status: response.status });
      }
      if (
        response.headers.get("content-type")?.split(";")[0].trim() !==
        "text/event-stream"
      ) {
        await response.body.cancel();
        throw new UiError("expectedStream", { job });
      }
      await readStream(response.body, onChunk, touch);
    } catch (error) {
      throw joined.aborted ? joined.reason : error;
    } finally {
      clearTimeout(timer);
    }
  }
}

export async function delay(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) throw signal.reason;
  await new Promise<void>((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, ms);
    signal.addEventListener("abort", abort, { once: true });
  });
}
