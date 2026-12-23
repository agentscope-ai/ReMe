import { spawn, spawnSync } from "node:child_process";
import { once } from "node:events";
import { copyFileSync, mkdirSync, readFileSync, renameSync, rmSync, unlinkSync, watch } from "node:fs";
import { connect, createServer } from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { stripVTControlCharacters } from "node:util";
import { defaultLanguage, languages } from "../../docs/.vitepress/i18n/index.mjs";

const site = path.resolve(import.meta.dirname, "..");
const root = path.dirname(site);
const next = path.join(site, ".generated/prompts-next");
const live = path.join(site, ".generated/prompts");
const inputs = [
  "docs/.vitepress/i18n", ...languages.map(lang => `docs/${lang}`),
  "reme/builtin/config", "reme/builtin/skills", "reme/components/agent/agent_wrapper",
  "reme/components/context_agent", "reme/components/client", "reme/steps/file_system", "reme/steps/inbox", "reme/steps/context_agent",
  "plugins/auto-finance/src/reme_auto_finance",
];

function generate() {
  const result = spawnSync(process.execPath, ["scripts/generate-content.mjs", "--stage-prompts"], {
    cwd: site, stdio: "inherit",
  });
  return result.status === 0;
}

function refresh() {
  if (!generate()) {
    console.error("Keeping the last valid preview. Save again to retry.");
    return;
  }
  for (const name of ["project-setup.json", "project-demo.json"]) {
    copyFileSync(path.join(next, ".vitepress", name), path.join(live, ".vitepress", name));
  }
  // Publish validated pages first. VitePress restarts on changes to imported dictionaries.
  for (const lang of languages) {
    for (const file of [
      `.vitepress/agents-${lang}.json`, `${lang}/prompts.md`, `${lang}/overview.md`,
      `${lang}/installation.md`, `${lang}/quick_start.md`,
      `${lang}/reference/skills.md`, `${lang}/reference/jobs.md`,
    ]) {
      copyFileSync(path.join(next, file), path.join(live, file));
    }
  }
  const changed = languages.map(lang => `.vitepress/i18n/${lang}.json`).filter(file =>
    !readFileSync(path.join(next, file)).equals(readFileSync(path.join(live, file))));
  // A YAML-only edit still needs a reload for sidebar entries and cached page data.
  if (!changed.length) changed.push(".vitepress/config.mts");
  for (const file of changed) copyFileSync(path.join(next, file), path.join(live, file));
  console.log("Updated prompt preview.");
}

// Ask the watcher in this checkout to stop its own child. Never kill a port owner.
process.chdir(site);
mkdirSync(".generated", { recursive: true });
const socket = process.platform === "win32"
  ? "\\\\.\\pipe\\reme-prompts-" + encodeURIComponent(site)
  : ".generated/prompts.sock";
const stop = process.argv.includes("--stop");
const restart = process.argv.includes("--restart");

async function existingPreview() {
  const client = connect(socket);
  try {
    await once(client, "connect");
  } catch (error) {
    if (error.code === "ECONNREFUSED") unlinkSync(socket);
    else if (error.code !== "ENOENT") throw error;
    return false;
  }
  client.write(stop || restart ? "stop" : "status");
  for await (const message of client) process.stdout.write(message);
  return true;
}

const running = await existingPreview();
if (stop || (running && !restart)) {
  if (!running) console.log("No prompt preview is running.");
  process.exit(0);
}

// VitePress recreates its server when config.mts changes. Pick a free port once
// so a second checkout cannot move to the first checkout's URL during a reload.
async function previewPort() {
  for (let port = 4187; port <= 65535; port++) {
    const probe = createServer();
    probe.listen(port, "127.0.0.1");
    try {
      await once(probe, "listening");
    } catch (error) {
      if (error.code === "EADDRINUSE") continue;
      throw error;
    }
    probe.close();
    return port;
  }
  throw new Error("No available prompt preview port.");
}

const port = await previewPort();
let url;
const control = createServer(client => {
  client.once("data", message => {
    if (message.toString() !== "stop") {
      client.end(url ? `Preview already running at ${url}\n` : "Preview is starting.\n");
      return;
    }
    server.kill("SIGTERM");
    server.once("exit", () => client.end("Stopped the prompt preview.\n"));
  });
});
control.listen(socket);
await once(control, "listening");
if (!generate()) {
  control.close();
  process.exit(1);
}
// A restart must also remove pages deleted since the previous preview.
rmSync(live, { recursive: true, force: true });
renameSync(next, live);
const cli = fileURLToPath(new URL("./bin/vitepress.js", import.meta.resolve("vitepress/package.json")));
const server = spawn(process.execPath, [cli, "dev", live, "--host", "127.0.0.1", "--port", String(port), "--strictPort"], {
  cwd: site, stdio: ["inherit", "pipe", "inherit"],
});
server.stdout.on("data", chunk => {
  process.stdout.write(chunk);
  const base = stripVTControlCharacters(chunk.toString()).match(/http:\/\/127\.0\.0\.1:\d+\//)?.[0];
  if (base && !url) {
    url = base + defaultLanguage + "/prompts";
    console.log(`Watching prompt YAML and Skills at ${url}`);
  }
});
server.on("exit", code => control.close(() => process.exit(code ?? 0)));
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => server.kill(signal));

let timer;
for (const dir of inputs) {
  watch(path.join(root, dir), { recursive: true }, (_, file) => {
    if (file && !/^(quick_start|installation)\.md$|\.ya?ml$|SKILL\.md$|\.json$/.test(file)) return;
    clearTimeout(timer);
    timer = setTimeout(refresh, 200);
  });
}
