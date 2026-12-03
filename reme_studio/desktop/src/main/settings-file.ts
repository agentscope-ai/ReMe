import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import lockfile from "proper-lockfile";
import { randomUUID } from "node:crypto";
import { dirname } from "node:path";
import type {
  SettingsBackend,
  Credentials,
} from "../../../client/src/settings-profile.ts";

export class SettingsFile implements SettingsBackend {
  constructor(readonly path: string) {}

  async read() {
    try {
      return await readFile(this.path, "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
      throw error;
    }
  }

  async replace(previous: string | null, next: string) {
    await mkdir(dirname(this.path), { recursive: true });
    const temp = this.path + "." + randomUUID() + ".tmp";
    try {
      await writeFile(temp, next, { mode: 0o600, flag: "wx" });
      const release = await lockfile.lock(this.path, {
        realpath: false,
        retries: { retries: 8, minTimeout: 10, maxTimeout: 250 },
      });
      try {
        if ((await this.read()) !== previous) return false;
        await rename(temp, this.path);
        return true;
      } finally {
        await release();
      }
    } finally {
      await rm(temp, { force: true });
    }
  }

  private async safeStorage() {
    const { safeStorage } = await import("electron");
    if (!(await safeStorage.isAsyncEncryptionAvailable()))
      throw new Error("System credential storage is unavailable.");
    return safeStorage;
  }

  async seal(endpoint: string, field: keyof Credentials, value: string) {
    const storage = await this.safeStorage();
    return (
      await storage.encryptStringAsync(JSON.stringify([endpoint, field, value]))
    ).toString("base64");
  }

  async open(endpoint: string, field: keyof Credentials, value: string) {
    const storage = await this.safeStorage();
    const { result } = await storage.decryptStringAsync(
      Buffer.from(value, "base64"),
    );
    const [address, key, secret] = JSON.parse(result);
    if (address !== endpoint || key !== field || typeof secret !== "string")
      throw new Error("Invalid saved credential.");
    return secret;
  }
}
