import assert from "node:assert/strict";
import { once } from "node:events";
import {
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  rm,
  stat,
  writeFile,
} from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { DesktopBackend } from "../src/main/backend.ts";
import { LocalBackendSettings } from "../src/main/local-backend-settings.ts";
import { Storage } from "../src/main/storage.ts";
import { SettingsProfile } from "../../client/src/settings-profile.ts";
import { MemorySettings } from "../../client/tests/storage-fixture.ts";

test("desktop launch settings share one profile with verified remote connections", async () => {
  const disk = new MemorySettings();
  const vault = new Map<string, string>();
  const protect = {
    async seal(scope: string, field: string, value: string) {
      const reference = `${scope}:${field}:${vault.size}`;
      vault.set(reference, value);
      return reference;
    },
    async open(scope: string, field: string, reference: string) {
      const value = vault.get(reference);
      if (!reference.startsWith(`${scope}:${field}:`) || !value)
        throw new Error("Locked vault");
      return value;
    },
  };
  const local = "http://127.0.0.1:2333";
  const moved = "http://[::1]:2444";
  const remote = "https://team-reme.hf.space";
  const file = {
    read: () => disk.read(),
    replace: (before: string | null, after: string) =>
      disk.replace(before, after),
    ...protect,
  };
  const profile = new SettingsProfile(file, undefined, true);
  await profile.load();
  assert.equal(profile.settings.endpoint, local);
  const backend = new LocalBackendSettings(profile, protect);
  assert.equal(await backend.load(), undefined);
  const save = await backend.prepare(
    {
      cli_args: { config: "proactive", workspace_dir: "workspace" },
      env: {
        LLM_API_KEY: "secret-model-value",
        LLM_BASE_URL: "https://models.example.com/v1",
      },
    },
    local,
  );
  await profile.saveConnection(
    remote,
    "huggingface",
    { platformToken: "remote-token" },
    true,
  );
  await save(local);
  assert.ok(!disk.text!.includes("secret-model-value"));

  const reopened = new SettingsProfile(file, undefined, true);
  await reopened.load();
  assert.equal(reopened.settings.endpoint, remote);
  const restored = new LocalBackendSettings(reopened, protect);
  assert.equal(restored.workspace, "workspace");
  assert.deepEqual((await restored.load())?.env, {
    LLM_API_KEY: "secret-model-value",
    LLM_BASE_URL: "https://models.example.com/v1",
  });
  await reopened.saveConnection(
    local,
    "local",
    { apiToken: "local-token" },
    true,
  );
  await (
    await restored.prepare(
      {
        cli_args: { config: "proactive", service: { host: "::1", port: 2444 } },
        env: { LLM_API_KEY: { keep: true } },
      },
      local,
    )
  )(moved);
  assert.equal(reopened.settings.endpoint, moved);
  assert.equal(reopened.settings.connectionMode, "local");
  assert.equal((await reopened.credentials(moved)).apiToken, "local-token");
  assert.equal((await restored.load())?.env.LLM_API_KEY, "secret-model-value");
  vault.clear();
  await assert.rejects(restored.load(), { key: "reconfigureLocalBackend" });
  await reopened.reset(reopened.revision);
  assert.equal(await restored.load(), undefined);
  assert.equal(reopened.settings.endpoint, local);
  assert.deepEqual(Object.keys(reopened.connections), [local]);
});

test("desktop migrates reporting choices and stores reminder receipts separately", async (t) => {
  const directory = await mkdtemp(
    path.join(tmpdir(), "reme-reporting-settings-"),
  );
  t.after(() => rm(directory, { recursive: true, force: true }));
  const storage = new Storage(directory);
  const endpoint = "https://team-reme.hf.space";
  const scope = storage.scope(endpoint, "/workspace");
  const other = storage.scope(endpoint, "/another-workspace");
  const settingsFile = path.join(directory, "settings.json");
  const presentationFile = path.join(directory, "presentation.json");
  const receipts = JSON.stringify({
    session: {
      initialized: true,
      receipts: { notice: { presented: true, userRead: false } },
    },
  });
  await writeFile(settingsFile, JSON.stringify({ theme: "dark", extra: true }));
  await writeFile(presentationFile, receipts);
  await writeFile(
    path.join(directory, "dialogue-sources.json"),
    JSON.stringify({ [scope]: ["codex"], [other]: ["claude_code"] }),
  );

  await storage.load();
  assert.deepEqual(storage.profile.getDialogueSources(scope), ["codex"]);
  assert.deepEqual(storage.profile.getDialogueSources(other), ["claude_code"]);
  assert.deepEqual((await readdir(directory)).sort(), [
    "presentation.json",
    "settings.json",
  ]);
  await storage.profile.setDialogueSource(scope, "codex", false);
  const saved = JSON.parse(await readFile(settingsFile, "utf8"));
  assert.deepEqual(saved, {
    theme: "dark",
    extra: true,
    dialogueSources: { [scope]: [], [other]: ["claude_code"] },
  });
  assert.equal(await readFile(presentationFile, "utf8"), receipts);

  const reopened = new Storage(directory);
  await reopened.load();
  assert.deepEqual(reopened.profile.getDialogueSources(scope), []);
  assert.deepEqual(reopened.profile.getDialogueSources(other), ["claude_code"]);
  await reopened.profile.reset(reopened.profile.revision);
  await reopened.load();
  assert.deepEqual(reopened.profile.getDialogueSources(other), []);
  assert.equal(await readFile(presentationFile, "utf8"), receipts);
});

test("new reporting settings take precedence and a conflicting legacy file is recoverable", async (t) => {
  const directory = await mkdtemp(
    path.join(tmpdir(), "reme-reporting-settings-"),
  );
  t.after(() => rm(directory, { recursive: true, force: true }));
  const legacy = JSON.stringify({ workspace: ["codex"] });
  await writeFile(path.join(directory, "dialogue-sources.json"), legacy);
  await writeFile(
    path.join(directory, "settings.json"),
    JSON.stringify({ dialogueSources: { workspace: [] } }),
  );

  const storage = new Storage(directory);
  await storage.load();
  assert.deepEqual(storage.profile.getDialogueSources("workspace"), []);
  const files = (await readdir(directory)).sort();
  assert.equal(files.length, 2);
  assert.match(files[0], /^dialogue-sources\.json\..+\.bak$/);
  assert.equal(await readFile(path.join(directory, files[0]), "utf8"), legacy);
  await storage.profile.reset(storage.profile.revision);
  await storage.load();
  assert.deepEqual(storage.profile.getDialogueSources("workspace"), []);
});

test("an external listener owns its port through authentication and service restarts", async () => {
  const temp = await mkdtemp(path.join(tmpdir(), "reme-backend-"));
  const directory = path.join(temp, "owned");
  const server = createServer((_req, res) => res.writeHead(401).end());
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address();
  assert.ok(address && typeof address !== "string");
  const endpoint = `http://127.0.0.1:${address.port}`;
  const backend = new DesktopBackend(temp, directory, endpoint);
  try {
    const response = await backend.fetch(endpoint + "/get_client_info");
    assert.equal(response.status, 401);
    assert.equal(backend.owned, false);
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await assert.rejects(backend.fetch(endpoint + "/get_client_info"));
    await assert.rejects(stat(directory), { code: "ENOENT" });
  } finally {
    server.close();
    await backend.close();
    await rm(temp, { recursive: true, force: true });
  }
});

test("a fresh desktop workspace uses the home directory and recognizes the previous default", async () => {
  const directory = await mkdtemp(
    path.join(tmpdir(), "reme-desktop-workspace-"),
  );
  try {
    const backend = new DesktopBackend(
      directory,
      directory,
      "http://127.0.0.1:2333",
    );
    assert.equal(backend.workspace, "~/.reme/");
    const previous = path.join(directory, "workspace");
    await mkdir(previous);
    assert.equal(backend.workspace, previous);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
