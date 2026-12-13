import { spawn, type ChildProcess } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import {
  desktopDefaultWorkspace,
  desktopSetupModelFields,
  replacementEndpoint,
  setupModelFields,
  type BackendRequest,
  type LaunchConfig,
  type LaunchInput,
} from "../../../client/src/backend.ts";
import { UiError } from "../../../client/src/i18n.ts";
import { ReMeClient } from "../../../client/src/reme-client.ts";
import type { JobResponse } from "../../../client/src/protocol.ts";
import type { LocalBackendSettings } from "./local-backend-settings.ts";

export const setupWorkspace = ".setup";

type RestartRequest = Extract<BackendRequest, { action: "restart_service" }>;
type RestartReply = {
  answer: LaunchConfig["metadata"]["listener"] & { run_id: string };
};

export function bundledPython(directory: string) {
  return path.join(
    directory,
    "python",
    process.platform === "win32" ? "python.exe" : "bin/python3",
  );
}

/** Only a refused connection on the local ReMe port can start a desktop-owned service. */
export class DesktopBackend {
  private child?: ChildProcess;
  private exited = Promise.resolve<number | null>(0);
  private closing = false;
  private external = false;
  private starting?: Promise<void>;
  private configuring?: Promise<void>;
  private initialLaunch?: { input: LaunchInput; fresh: boolean };
  private updating = false;
  private recovery = false;

  get workspace() {
    const previous = path.join(this.directory, "workspace");
    return (
      this.settings?.workspace ??
      (existsSync(previous) ? previous : desktopDefaultWorkspace)
    );
  }

  get owned() {
    return Boolean(this.child?.pid);
  }

  constructor(
    private readonly bundle: string,
    private readonly directory: string,
    private endpoint: string,
    private readonly settings?: LocalBackendSettings,
    private readonly reportError: (error: unknown) => void = () => {},
  ) {}

  owns(endpoint: string): boolean {
    return this.owned && !this.external && endpoint === this.endpoint;
  }

  readonly fetch: typeof fetch = async (input, init) => {
    if (String(input) !== this.endpoint + "/service_info" || this.external)
      return fetch(input, init);
    await this.starting;
    await this.configuring;
    let response: Response;
    try {
      response = await fetch(input, init);
      // Keep an external service's port free while its supervisor replaces a worker.
      if (!this.child) this.external = true;
    } catch (error) {
      if (
        this.closing ||
        this.external ||
        !connectionRefused(error) ||
        init?.signal?.aborted
      )
        throw error;
      if (this.updating) throw error;
      if (!this.child) {
        this.starting ??= this.start().finally(() => {
          this.starting = undefined;
        });
        await this.starting;
      }
      const child = this.child;
      if (!child) throw error;
      for (;;) {
        try {
          response = await fetch(input, init);
          break;
        } catch (cause) {
          if (!connectionRefused(cause) || this.closing || this.child !== child)
            throw cause;
          await delay(250, undefined, { signal: init?.signal ?? undefined });
        }
      }
    }
    if (this.child && response.ok && (this.initialLaunch || this.configuring)) {
      await response.body?.cancel();
      if (!this.configuring && this.initialLaunch) {
        const launch = this.initialLaunch;
        this.initialLaunch = undefined;
        const token = new Headers(init?.headers).get("X-ReMe-API-Token") ?? "";
        this.configuring = this.configure(
          launch.input,
          token,
          launch.fresh,
        ).finally(() => {
          this.configuring = undefined;
        });
      }
      await this.configuring;
      return fetch(input, init);
    }
    return response;
  };

  private async start() {
    let saved: LaunchInput | undefined;
    if (!this.recovery) {
      try {
        saved = await this.settings?.load();
      } catch (error) {
        this.reportError(error);
        this.recovery = true;
      }
    }
    if (this.closing || this.updating || this.child) return;
    const endpoint = new URL(this.endpoint);
    const host = endpoint.hostname.replace(/^\[|\]$/g, "");
    const port = Number(endpoint.port || 80);
    const launch: LaunchInput = saved ?? {
      cli_args: {
        config: "studio",
        workspace_dir: this.workspace,
        language: this.settings?.language ?? "en",
        service: { backend: "http", host, port },
      },
      env: {},
    };
    this.initialLaunch = this.recovery
      ? undefined
      : { input: launch, fresh: !saved };
    mkdirSync(this.directory, { recursive: true });
    const child = spawn(
      bundledPython(this.bundle),
      [
        "-m",
        "reme.reme",
        "start",
        "config=studio",
        `service.host=${host}`,
        `service.port=${port}`,
        `workspace_dir=${setupWorkspace}`,
        "exit_on_stdin_eof=true",
      ],
      {
        cwd: this.directory,
        detached: process.platform !== "win32",
        windowsHide: true,
        stdio: ["pipe", "ignore", "inherit"],
        env: {
          ...process.env,
          PYTHONPATH: path.join(this.bundle, "packages"),
          PYTHONSAFEPATH: "1",
          PYTHONNOUSERSITE: "1",
          PYTHONDONTWRITEBYTECODE: "1",
          REME_WEB_STATIC_DIR: path.join(this.bundle, "web"),
        },
      },
    );
    this.child = child;
    child.once("error", (error) =>
      console.warn("Local ReMe service:", error.message),
    );
    child.stdin?.on("error", () => {
      /* The child may already have closed the pipe. */
    });
    this.exited = new Promise((resolve) =>
      child.once("close", (code) => {
        this.child = undefined;
        if (code !== 0 && saved && !this.closing && !this.updating) {
          this.recovery = true;
          this.reportError(new UiError("reconfigureLocalBackend"));
        }
        resolve(code);
      }),
    );
  }

  private async configure(
    settings: LaunchInput,
    token: string,
    fresh: boolean,
  ): Promise<void> {
    const client = new ReMeClient(this.endpoint, fetch, token);
    const signal = AbortSignal.timeout(130_000);
    this.updating = true;
    try {
      const current = (await client.manage(
        { type: "backend", action: "get_launch_config" },
        signal,
      )) as LaunchConfig;
      if (
        current.answer.cli_args.config !== "studio" ||
        current.answer.cli_args.workspace_dir !== setupWorkspace
      ) {
        this.external = true;
        return;
      }
      if (missingModelFields(settings, current, fresh).length) return;
      const next = (await client.manage(
        {
          type: "backend",
          action: "restart_service",
          settings,
          runId: current.metadata.run_id,
        },
        signal,
      )) as RestartReply;
      await this.waitForWorker(this.endpoint, next.answer.run_id);
    } catch (error) {
      if (!this.closing) {
        this.recovery = true;
        await this.stop().catch(this.reportError);
        this.reportError(error);
      }
      throw error;
    } finally {
      this.updating = false;
    }
  }

  async restart(
    request: RestartRequest,
    invoke: (request: BackendRequest) => Promise<JobResponse>,
  ): Promise<JobResponse> {
    if (this.updating || this.closing || !this.owned || !this.settings)
      throw new UiError("busy");
    this.updating = true;
    let accepted = false;
    try {
      const current = (
        await invoke({ type: "backend", action: "get_launch_config" })
      ).answer as LaunchConfig;
      const missing = missingModelFields(
        request.settings,
        current,
        current.answer.cli_args.workspace_dir === setupWorkspace,
      );
      if (missing.length)
        throw new UiError("backendMissingModelFields", {
          fields: missing.join(", "),
        });
      const save = await this.settings.prepare(request.settings, this.endpoint);
      const result = await invoke(request);
      accepted = true;
      const next = (result.answer as RestartReply).answer;
      const endpoint = replacementEndpoint(
        this.endpoint,
        current.metadata.listener,
        next,
      ).origin;
      await this.waitForWorker(endpoint, next.run_id);
      await save(endpoint);
      this.endpoint = endpoint;
      this.recovery = false;
      return result;
    } catch (error) {
      if (accepted && !this.closing) await this.stop().catch(this.reportError);
      throw error;
    } finally {
      this.updating = false;
    }
  }

  private async waitForWorker(endpoint: string, runId: string): Promise<void> {
    const deadline = Date.now() + 120_000;
    while (this.child && !this.closing && Date.now() < deadline) {
      const ready = await fetch(endpoint + "/health_check", {
        headers: { "If-Match": runId },
        signal: AbortSignal.timeout(2000),
        redirect: "error",
      })
        .then(async (response) => {
          if (!response.ok) {
            await response.body?.cancel();
            return false;
          }
          return (await response.json()).run_id === runId;
        })
        .catch(() => false);
      if (ready && this.child && !this.closing) return;
      await delay(300);
    }
    throw new UiError("backendRestartTimeout");
  }

  async reset(apply: () => Promise<void>, endpoint: string): Promise<void> {
    if (this.updating) throw new UiError("busy");
    this.updating = true;
    try {
      await apply();
      await this.stop().catch(this.reportError);
      this.endpoint = endpoint;
      this.external = false;
      this.recovery = false;
    } finally {
      this.updating = false;
    }
  }

  async close() {
    this.closing = true;
    await this.stop();
  }

  private async stop() {
    await this.starting;
    this.initialLaunch = undefined;
    if (!this.child) return;
    this.child.stdin?.end();
    // The supervisor gets 8s to reap the worker. Intervene only if it also stalls.
    const watchdog = setTimeout(() => this.forceClose(), 9000);
    try {
      const code = await this.exited;
      if (code !== 0)
        throw new Error(
          `Local ReMe service exited with status ${code ?? "signal"}`,
        );
    } finally {
      clearTimeout(watchdog);
    }
  }

  private forceClose() {
    const pid = this.child?.pid;
    if (!pid) return;
    console.error(
      "Local ReMe supervisor did not exit. Terminating its process tree.",
    );
    if (process.platform === "win32") {
      spawn("taskkill", ["/PID", String(pid), "/T", "/F"], {
        windowsHide: true,
        stdio: "ignore",
      })
        .on("error", console.error)
        .unref();
    } else {
      try {
        process.kill(-pid, "SIGKILL");
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ESRCH")
          console.error(error);
      }
    }
  }
}

function missingModelFields(
  settings: LaunchInput,
  current: LaunchConfig,
  fresh: boolean,
): string[] {
  const fields = setupModelFields(settings);
  return (fresh && fields.length ? desktopSetupModelFields : fields).filter(
    (name) => {
      const value = settings.env[name];
      return value === undefined
        ? !current.metadata.env_fields[name]?.default_set
        : typeof value === "string"
          ? !value.trim()
          : !value;
    },
  );
}

function connectionRefused(error: unknown) {
  return (
    error instanceof TypeError &&
    (error.cause as NodeJS.ErrnoException | undefined)?.code === "ECONNREFUSED"
  );
}
