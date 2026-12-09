import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import {
  LocationPermissionError,
  type LocationSource,
} from "../../../client/src/location.ts";

const capture = promisify(execFile);

export function desktopLocation(folder: string): LocationSource | undefined {
  const platform =
    process.platform === "darwin"
      ? "macos"
      : process.platform === "win32"
        ? "windows"
        : undefined;
  if (!platform) return undefined;
  const executable = path.join(
    folder,
    platform === "macos"
      ? "ReMe Location.app/Contents/MacOS/ReMeLocation"
      : "ReMeLocation.exe",
  );
  if (!existsSync(executable)) return undefined;
  return {
    platform,
    async sample(signal, prompt) {
      const { stdout } = await capture(executable, prompt ? ["--prompt"] : [], {
        signal,
        timeout: prompt ? 90_000 : 16_000,
        maxBuffer: 4096,
        windowsHide: !prompt,
      });
      const result = JSON.parse(stdout);
      if (result.status === "permission") throw new LocationPermissionError();
      if (result.status !== "ok") throw new Error("Location is unavailable");
      return {
        latitude: result.latitude,
        longitude: result.longitude,
        accuracy_m: result.accuracy_m,
        captured_at: new Date(result.timestamp).toISOString(),
      };
    },
  };
}
