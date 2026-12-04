import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtemp, rm, stat } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { DesktopBackend } from "../src/main/backend.ts";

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
