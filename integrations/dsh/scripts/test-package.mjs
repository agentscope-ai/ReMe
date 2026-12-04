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
    "dist/index.d.ts",
    "dist/client.js",
    "cordis.patch.yml",
    "README.md",
  ]) {
    assert.ok(files.has(file), `missing ${file}`);
  }
  assert.ok(![...files].some((file) => file.includes("openclaw")));

  // Exercise the supported floor, development host, and newest supported release.
  // Source tests and TypeScript compilation already run once in npm test/prepare.
  for (const host of ["minimum", "current", "0.2.2-alpha.2"]) {
    const consumer = path.join(temporaryDirectory, host);
    await mkdir(consumer);
    const dependencies = Object.fromEntries(
      Object.entries(manifest.peerDependencies).map(([name, range]) => [
        name,
        host === "minimum"
          ? semver.minVersion(range).version
          : manifest.devDependencies[name],
      ]),
    );
    if (host === "0.2.2-alpha.2") {
      for (const name of Object.keys(dependencies)) {
        if (name.startsWith("@deepseek-ai/dsh-")) dependencies[name] = host;
      }
      dependencies["@deepseek-ai/cordis"] = "4.0.6-alpha.1";
      dependencies["@deepseek-ai/schemastery"] = "3.18.6-alpha.1";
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
    process.stdout.write(`DSH ${host}: packed import passed\n`);
  }
} finally {
  await rm(temporaryDirectory, { force: true, recursive: true });
}
