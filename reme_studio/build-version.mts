import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";

const repository = new URL("../", import.meta.url);

export function studioRevision(): string {
  const supplied = process.env.REME_STUDIO_REVISION?.trim();
  if (supplied) {
    if (!/^(?:[0-9a-f]{40}|[0-9a-f]{64})$/i.test(supplied))
      throw new Error("REME_STUDIO_REVISION must be a full Git commit ID.");
    return supplied.toLowerCase();
  }
  if (!existsSync(new URL(".git", repository))) return "";
  const result = spawnSync("git", ["rev-parse", "--verify", "HEAD"], {
    cwd: repository,
    encoding: "utf8",
    windowsHide: true,
  });
  return result.status === 0 ? result.stdout.trim() : "";
}

export function studioVersion(): string {
  const source = readFileSync(new URL("reme/_version.py", repository), "utf8");
  const version = source.match(/^__version__ = "([^"]+)"$/m)?.[1];
  if (!version) throw new Error("Missing ReMe version.");
  const revision = studioRevision();
  return revision ? `${version} (${revision.slice(0, 7)})` : version;
}
