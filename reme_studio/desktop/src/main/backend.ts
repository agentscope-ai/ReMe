import { spawn, type ChildProcess } from "node:child_process";
import { mkdirSync } from "node:fs";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";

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

  get owned() {
    return Boolean(this.child?.pid);
  }

  constructor(
    private readonly bundle: string,
    private readonly directory: string,
    private readonly endpoint: string,
  ) {}

  readonly fetch: typeof fetch = async (input, init) => {
    if (String(input) !== this.endpoint + "/get_client_info" || this.external)
      return fetch(input, init);
    try {
      const response = await fetch(input, init);
      // Keep an external service's port free while its supervisor replaces a worker.
      if (!this.child) this.external = true;
      return response;
    } catch (error) {
      if (
        this.closing ||
        this.external ||
        !connectionRefused(error) ||
        init?.signal?.aborted
      )
        throw error;
      if (!this.child) this.start();
    }
    // Concurrent subscribers share the process while each request keeps its own deadline.
    const child = this.child;
    while (!this.closing && this.child === child) {
      await delay(250, undefined, { signal: init?.signal ?? undefined });
      try {
        return await fetch(input, init);
      } catch (error) {
        if (!connectionRefused(error)) throw error;
      }
    }
    return fetch(input, init);
  };

  private start() {
    mkdirSync(this.directory, { recursive: true });
    const child = spawn(
      bundledPython(this.bundle),
      [
        "-m",
        "reme.reme",
        "start",
        "config=proactive",
        "service.host=127.0.0.1",
        "service.timeout_graceful_shutdown=2",
        `service.port=${new URL(this.endpoint).port || "80"}`,
        "workspace_dir=workspace",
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
        resolve(code);
      }),
    );
  }

  async close() {
    this.closing = true;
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

function connectionRefused(error: unknown) {
  return (
    error instanceof TypeError &&
    (error.cause as NodeJS.ErrnoException | undefined)?.code === "ECONNREFUSED"
  );
}
