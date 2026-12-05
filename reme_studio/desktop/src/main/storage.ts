import { createHash } from "node:crypto";
import type { ClientStorage } from "../../../client/src/settings.ts";
import { SettingsProfile } from "../../../client/src/settings-profile.ts";
import { SettingsFile } from "./settings-file.ts";
import { LocalBackendSettings } from "./local-backend-settings.ts";
import { UiError } from "../../../client/src/i18n.ts";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import path from "node:path";
import {
  dialogueSources,
  type Presentation,
  type Settings,
  type DialogueSource,
} from "../../../client/src/protocol.ts";

async function load<T>(file: string, fallback: T): Promise<T> {
  let content: string;
  try {
    content = await readFile(file, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return fallback;
    throw error;
  }
  try {
    return JSON.parse(content) as T;
  } catch {
    throw new UiError("invalidSettingsJson", { file });
  }
}

/** Writes are serialized and atomically renamed; conversation content stays on ReMe. */
export class Storage implements ClientStorage {
  scope(endpoint: string, workspace: string): string {
    return createHash("sha256")
      .update(endpoint + "\n" + workspace)
      .digest("hex");
  }

  readonly profile: SettingsProfile;
  readonly localBackend: LocalBackendSettings;
  get settings() {
    return this.profile.settings;
  }
  private geometry: Partial<Settings> = {};
  rememberWindow(
    update: Pick<
      Partial<Settings>,
      "anchor" | "windowBounds" | "companionVisible"
    >,
  ) {
    Object.assign(this.geometry, update);
  }
  dialogueSources: Record<string, DialogueSource[]> = {};
  presentations: Record<string, Presentation> = {};
  private writing: Promise<void> = Promise.resolve();
  private dirty = false;
  constructor(readonly directory: string) {
    const file = new SettingsFile(path.join(directory, "settings.json"));
    this.profile = new SettingsProfile(file, undefined, true);
    this.localBackend = new LocalBackendSettings(this.profile, file);
  }

  async load(): Promise<void> {
    const choices = await load<Record<string, unknown> | null>(
      path.join(this.directory, "dialogue-sources.json"),
      {},
    );
    this.dialogueSources = Object.fromEntries(
      Object.entries(choices ?? {}).map(([scope, sources]) => [
        scope,
        dialogueSources.filter(
          (source) => Array.isArray(sources) && sources.includes(source),
        ),
      ]),
    );
    this.presentations = await load(
      path.join(this.directory, "presentation.json"),
      {},
    );
    if (
      !this.presentations ||
      typeof this.presentations !== "object" ||
      Array.isArray(this.presentations)
    ) {
      throw new UiError("invalidPresentation");
    }
    for (const value of Object.values(this.presentations)) {
      if (
        !value ||
        typeof value.initialized !== "boolean" ||
        !value.receipts ||
        typeof value.receipts !== "object"
      ) {
        throw new UiError("invalidReceipts");
      }
      for (const receipt of Object.values(value.receipts)) {
        if (
          !receipt ||
          typeof receipt.presented !== "boolean" ||
          typeof receipt.userRead !== "boolean" ||
          (receipt.snoozeUntil !== undefined &&
            (!Number.isFinite(receipt.snoozeUntil) || receipt.snoozeUntil < 0))
        ) {
          throw new UiError("invalidReceipts");
        }
      }
    }
    await this.profile.load();
  }

  presentation(key: string): Presentation {
    return (this.presentations[key] ??= { initialized: false, receipts: {} });
  }

  changed(): void {
    this.dirty = true;
  }

  async flush(): Promise<void> {
    if (!this.dirty && !Object.keys(this.geometry).length) return this.writing;
    const files = this.dirty
      ? [
          [
            "dialogue-sources.json",
            JSON.stringify(this.dialogueSources) + "\n",
          ],
          [
            "presentation.json",
            JSON.stringify(this.presentations, null, 2) + "\n",
          ],
        ]
      : [];
    this.dirty = false;
    const geometry = this.geometry;
    this.geometry = {};
    const write = async () => {
      await mkdir(this.directory, { recursive: true });
      for (const [name, content] of files) {
        const file = path.join(this.directory, name);
        await writeFile(file + ".tmp", content, { mode: 0o600 });
        await rename(file + ".tmp", file);
      }
      await this.profile.preferences(geometry);
    };
    const result = this.writing.then(write);
    this.writing = result.catch((error) => {
      if (files.length) this.dirty = true;
      if (!(error instanceof UiError))
        this.geometry = { ...geometry, ...this.geometry };
    });
    return result;
  }
}
