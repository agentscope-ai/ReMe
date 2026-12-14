import { execFile } from "node:child_process";
import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import semver from "semver";

const execFileAsync = promisify(execFile);
const root = fileURLToPath(new URL("..", import.meta.url));
const manifest = JSON.parse(
  await readFile(path.join(root, "package.json"), "utf8"),
);
const temporaryDirectory = await mkdtemp(
  path.join(tmpdir(), "reme-dsh-package-"),
);
const npmCommand = process.env.npm_execpath
  ? [process.execPath, [process.env.npm_execpath]]
  : ["npm", []];

async function npm(args, cwd) {
  try {
    return await execFileAsync(npmCommand[0], [...npmCommand[1], ...args], {
      cwd,
      maxBuffer: 1024 * 1024,
    });
  } catch (error) {
    process.stderr.write(String(error.stderr ?? "").slice(-4000));
    throw error;
  }
}

try {
  const { stdout } = await npm(
    [
      "pack",
      "--json",
      "--ignore-scripts",
      "--pack-destination",
      temporaryDirectory,
    ],
    root,
  );
  const [packed] = JSON.parse(stdout);
  const files = new Set(packed.files.map(({ path: file }) => file));
  for (const file of [
    "dist/index.js",
    "dist/client.js",
    "cordis.patch.yml",
    "README.md",
  ]) {
    assert.ok(files.has(file), `missing ${file}`);
  }
  assert.ok(![...files].some((file) => file.includes("openclaw")));

  // Exercise the supported floor, the development host, and every supported
  // release line. Each release line pins the framework versions DSH shipped with
  // it: cordis and schemastery are peer ranges too, so a line that only moves the
  // dsh packages would resolve a framework the plugin never sees in the wild.
  //
  // What this proves is deliberately narrow: the packed tarball installs, and the
  // host module imports with the exports the plugin declares. Source tests and
  // TypeScript compilation run once in npm test/prepare; nothing here builds per
  // host, runs the suite per host, or exercises a real Host or Client.
  //
  // `current` follows devDependencies, so it now resolves to 0.3.0-rc.2 and
  // duplicates the explicit 0.3.0-rc.2 row. Both stay: `current` tracks the
  // development target, and the explicit per-line rows are what keeps the older
  // releases covered once it moves on. 0.2.1-rc.2 is pinned for that reason --
  // it was the `current` row until the development target moved.
  for (const host of [
    { label: "minimum" },
    { label: "current" },
    {
      label: "0.2.1-rc.2",
      dsh: "0.2.1-rc.2",
      cordis: "4.0.5",
      schemastery: "3.18.5",
    },
    {
      label: "0.2.2-alpha.2",
      dsh: "0.2.2-alpha.2",
      cordis: "4.0.6-alpha.1",
      schemastery: "3.18.6-alpha.1",
    },
    {
      label: "0.3.0-rc.2",
      dsh: "0.3.0-rc.2",
      cordis: "4.2.0",
      schemastery: "3.20.0",
    },
  ]) {
    const consumer = path.join(temporaryDirectory, host.label);
    await mkdir(consumer);
    const dependencies = Object.fromEntries(
      Object.entries(manifest.peerDependencies).map(([name, range]) => [
        name,
        host.label === "minimum"
          ? semver.minVersion(range).version
          : manifest.devDependencies[name],
      ]),
    );
    if (host.dsh !== undefined) {
      for (const name of Object.keys(dependencies)) {
        if (name.startsWith("@deepseek-ai/dsh-")) dependencies[name] = host.dsh;
      }
      dependencies["@deepseek-ai/cordis"] = host.cordis;
      dependencies["@deepseek-ai/schemastery"] = host.schemastery;
    }
    dependencies[manifest.name] = path.join(
      temporaryDirectory,
      packed.filename,
    );
    await writeFile(
      path.join(consumer, "package.json"),
      JSON.stringify({ private: true, type: "module", dependencies }),
    );
    await npm(
      [
        "install",
        "--ignore-scripts",
        "--no-audit",
        "--no-fund",
        "--fetch-retries=0",
        "--fetch-timeout=30000",
      ],
      consumer,
    );
    await execFileAsync(
      process.execPath,
      [
        "--input-type=module",
        "--eval",
        `const plugin = await import(${JSON.stringify(manifest.name)});
         if (typeof plugin.apply !== "function" || !Array.isArray(plugin.inject) || plugin.Config === undefined)
           throw new Error("missing host plugin exports");`,
      ],
      { cwd: consumer },
    );
    process.stdout.write(`DSH ${host.label}: packed import passed\n`);
  }
} finally {
  await rm(temporaryDirectory, { force: true, recursive: true });
}
