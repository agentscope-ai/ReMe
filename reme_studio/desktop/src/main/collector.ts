import { spawn, type ChildProcess } from "node:child_process";
import { bundledPython } from "./backend.ts";
import { once } from "node:events";
import { mkdir } from "node:fs/promises";
import { createInterface } from "node:readline";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import type {
  DialogueSource,
  StudioState,
} from "../../../client/src/protocol.ts";

type Phase = NonNullable<StudioState["collector"]>["phase"];
interface Target {
  workspace: string;
  endpoint: string;
  remoteWorkspace: string;
  sources: DialogueSource[];
  apiToken: string;
  platformToken: string;
}

/** Own the dialogue jobs for one remote workspace at a time. */
export class DesktopCollector {
  private signature = "";
  private stop?: AbortController;
  private task = Promise.resolve();
  private child?: ChildProcess;
  phase: Phase;

  constructor(
    private readonly backend: string,
    private readonly changed: () => void,
  ) {}

  configure(target: Target | null) {
    const signature = target ? JSON.stringify(target) : "";
    if (this.signature === signature) return;
    this.signature = signature;
    this.stop?.abort();
    this.phase = target ? "starting" : undefined;
    if (!target) return;
    const { signal } = (this.stop = new AbortController());
    this.task = this.task.then(async () => {
      while (!signal.aborted) {
        try {
          await this.run(target, signal);
        } catch (error) {
          if (!signal.aborted)
            console.warn(
              "Local ReMe collector:",
              error instanceof Error ? error.message : "unavailable",
            );
        }
        if (signal.aborted) break;
        this.phase = "retrying";
        this.changed();
        await delay(5000, undefined, { signal }).catch(() => {});
      }
    });
  }

  async close() {
    this.configure(null);
    await this.task;
  }

  forceClose() {
    this.child?.kill("SIGKILL");
  }

  private async run(target: Target, signal: AbortSignal) {
    await mkdir(target.workspace, { recursive: true });
    signal.throwIfAborted();
    const child = spawn(
      bundledPython(this.backend),
      [
        "-P",
        path.join(this.backend, "run-collector.py"),
        target.endpoint,
        target.remoteWorkspace,
        ...target.sources,
      ],
      {
        cwd: target.workspace,
        windowsHide: true,
        stdio: ["pipe", "pipe", "ignore"],
        env: {
          ...process.env,
          PYTHONPATH: path.join(this.backend, "packages"),
          PYTHONNOUSERSITE: "1",
          PYTHONDONTWRITEBYTECODE: "1",
          REME_REMOTE_API_TOKEN: target.apiToken,
          REME_REMOTE_PLATFORM_TOKEN: target.platformToken,
        },
      },
    );
    this.child = child;
    let kill: ReturnType<typeof setTimeout> | undefined;
    const stop = () => {
      child.stdin.end();
      kill ??= setTimeout(() => child.kill("SIGKILL"), 5000);
    };
    const startup = setTimeout(stop, 60000);
    const output = createInterface({ input: child.stdout });
    output.on("line", (line) => {
      if (line !== "ready" || signal.aborted || kill) return;
      clearTimeout(startup);
      this.phase = "running";
      this.changed();
    });
    signal.addEventListener("abort", stop, { once: true });
    try {
      const [code, termination] = await once(child, "exit");
      if (code !== 0 && !signal.aborted)
        throw new Error(`Collector exited with status ${code ?? termination}`);
    } finally {
      this.child = undefined;
      clearTimeout(startup);
      clearTimeout(kill);
      output.close();
      signal.removeEventListener("abort", stop);
    }
  }
}
