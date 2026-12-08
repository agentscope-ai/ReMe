import { createHash, randomUUID } from "node:crypto";
import type { ClientStorage } from "../../../client/src/settings.ts";
import { SettingsProfile } from "../../../client/src/settings-profile.ts";
import { SettingsFile } from "./settings-file.ts";
import { LocalBackendSettings } from "./local-backend-settings.ts";
import { UiError } from "../../../client/src/i18n.ts";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import type { Presentation, Settings } from "../../../client/src/protocol.ts";

async function read(file: string): Promise<string | null> {
  try {
    return await readFile(file, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}

function parse<T>(content: string, file: string): T {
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
  presentations: Record<string, Presentation> = {};
  private writing: Promise<void> = Promise.resolve();
  private dirty = false;
  constructor(readonly directory: string) {
    const file = new SettingsFile(path.join(directory, "settings.json"));
    this.profile = new SettingsProfile(file, undefined, true);
    this.localBackend = new LocalBackendSettings(this.profile, file);
  }

  async load(): Promise<void> {
    const file = path.join(this.directory, "presentation.json");
    const content = await read(file);
    this.presentations = content === null ? {} : parse(content, file);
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
    await this.migrateDialogueSources();
  }

  private async migrateDialogueSources(): Promise<void> {
    const file = path.join(this.directory, "dialogue-sources.json");
    const content = await read(file);
    if (content === null) return;
    const choices = parse<Record<string, unknown> | null>(content, file);
    if (!choices || typeof choices !== "object" || Array.isArray(choices))
      return;
    const stored = await this.profile.importDialogueSources(choices);
    if (!stored) return;
    const copied = Object.entries(choices).every(
      ([scope, value]) =>
        Object.hasOwn(stored, scope) &&
        JSON.stringify(stored[scope]) === JSON.stringify(value),
    );
    const backup = `${file}.${randomUUID()}.bak`;
    try {
      await rename(file, backup);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
      throw error;
    }
    if (copied && (await read(backup)) === content)
      await rm(backup, { force: true });
  }

  presentation(key: string): Presentation {
    return (this.presentations[key] ??= { initialized: false, receipts: {} });
  }

  changed(): void {
    this.dirty = true;
  }

  async flush(): Promise<void> {
    if (!this.dirty && !Object.keys(this.geometry).length) return this.writing;
    const presentation = this.dirty
      ? JSON.stringify(this.presentations, null, 2) + "\n"
      : undefined;
    this.dirty = false;
    const geometry = this.geometry;
    this.geometry = {};
    const write = async () => {
      if (presentation !== undefined) {
        await mkdir(this.directory, { recursive: true });
        const file = path.join(this.directory, "presentation.json");
        await writeFile(file + ".tmp", presentation, { mode: 0o600 });
        await rename(file + ".tmp", file);
      }
      await this.profile.preferences(geometry);
    };
    const result = this.writing.then(write);
    this.writing = result.catch((error) => {
      if (presentation !== undefined) this.dirty = true;
      if (!(error instanceof UiError))
        this.geometry = { ...geometry, ...this.geometry };
    });
    return result;
  }
}
