import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdir, mkdtemp, rm, stat } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { DesktopBackend } from "../src/main/backend.ts";
import { LocalBackendSettings } from "../src/main/local-backend-settings.ts";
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
