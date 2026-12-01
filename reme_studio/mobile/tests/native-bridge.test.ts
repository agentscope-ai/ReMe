import assert from "node:assert/strict";
import test from "node:test";
import { ReMeClient } from "../../client/src/reme-client.ts";
import { UiError } from "../../client/src/i18n.ts";

test("iOS management preserves administrator tokens and their endpoint scope", async () => {
  const endpoint = "http://192.168.1.10:2333";
  const requests: Record<string, unknown>[] = [];
  const unread = new Set<number>();
  const previous = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: {
      webkit: {
        messageHandlers: {
          remeStudio: {
            async postMessage(message: Record<string, unknown>) {
              const id = message.id as number;
              switch (message.action) {
                case "request.open":
                  requests.push(message);
                  unread.add(id);
                  return {
                    status:
                      message.url === endpoint + "/redirect"
                        ? 307
                        : message.adminToken === "test-admin"
                          ? 200
                          : 401,
                    contentType: "application/json",
                  };
                case "request.read":
                  return unread.delete(id) ? btoa('{"success":true}') : null;
                case "request.cancel":
                  unread.delete(id);
                  return true;
                default:
                  throw new Error(
                    `Unexpected native message: ${message.action}`,
                  );
              }
            },
          },
        },
      },
    },
  });
  try {
    const { iosFetch } = await import("../src/native-bridge.ts");
    assert.ok(iosFetch);
    const client = new ReMeClient(endpoint, iosFetch);
    const signal = new AbortController().signal;
    const credentials = { endpoint, token: "test-admin" };
    await client.manage(
      { type: "backend", action: "get_launch_config", credentials },
      signal,
    );
    await client.manage(
      {
        type: "backend",
        action: "restart_service",
        credentials,
        settings: { cli_args: {}, env: {} },
        runId: "first",
      },
      signal,
    );
    assert.equal(requests[0].url, endpoint + "/get_launch_config");
    assert.equal(requests[0].method, "POST");
    assert.equal(requests[1].ifMatch, "first");
    for (const request of requests) {
      assert.equal(request.adminToken, credentials.token);
      assert.equal(request.followRedirects, false);
      assert.equal(Object.hasOwn(request, "authorization"), false);
    }
    await assert.rejects(
      new ReMeClient("https://different.example", iosFetch).manage(
        { type: "backend", action: "get_launch_config", credentials },
        signal,
      ),
      (error) =>
        error instanceof UiError && error.key === "backendAuthRequired",
    );
    assert.equal(requests.at(-1)?.adminToken, "");

    await assert.rejects(
      iosFetch(endpoint + "/redirect", { redirect: "error" }),
      /Unexpected redirect/,
    );
    assert.equal(requests.at(-1)?.followRedirects, false);
    const legacy = await iosFetch(`${endpoint}/get_launch_config`, {
      headers: { Authorization: "Bearer test-admin" },
    });
    assert.equal(legacy.status, 401);
    await legacy.body?.cancel();
    assert.equal(requests.at(-1)?.adminToken, "");
    assert.equal(Object.hasOwn(requests.at(-1)!, "authorization"), false);
  } finally {
    if (previous) Object.defineProperty(globalThis, "window", previous);
    else Reflect.deleteProperty(globalThis, "window");
  }
});
