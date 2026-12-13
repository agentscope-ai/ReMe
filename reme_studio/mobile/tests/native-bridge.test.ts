import assert from "node:assert/strict";
import test from "node:test";
import { ReMeClient } from "../../client/src/reme-client.ts";
import { UiError } from "../../client/src/i18n.ts";

test("iOS management preserves API tokens and their endpoint scope", async () => {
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
                        : message.apiToken === "test-token"
                          ? 200
                          : 401,
                    contentType: "application/json",
                  };
                case "request.read":
                  return unread.delete(id)
                    ? btoa(
                        '{"success":true,"answer":{"launch_config":{"cli_args":{},"env":{}}}}',
                      )
                    : null;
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
    const { mobileFetch: iosFetch } = await import("../src/native-bridge.ts");
    assert.ok(iosFetch);
    const token = "test-token";
    const client = new ReMeClient(endpoint, iosFetch, token);
    const signal = new AbortController().signal;
    await client.manage(
      { type: "backend", action: "get_launch_config" },
      signal,
    );
    await client.manage(
      {
        type: "backend",
        action: "restart_service",
        settings: { cli_args: {}, env: {} },
        runId: "first",
      },
      signal,
    );
    assert.equal(requests[0].url, endpoint + "/service_info");
    assert.equal(requests[0].method, "POST");
    assert.equal(requests[1].ifMatch, "first");
    for (const request of requests) {
      assert.equal(request.apiToken, token);
      assert.equal(request.followRedirects, false);
      assert.equal(Object.hasOwn(request, "authorization"), false);
    }
    await assert.rejects(
      new ReMeClient("https://different.example", iosFetch).manage(
        { type: "backend", action: "get_launch_config" },
        signal,
      ),
      (error) => error instanceof UiError && error.key === "apiTokenRequired",
    );
    assert.equal(requests.at(-1)?.apiToken, "");

    await assert.rejects(
      iosFetch(endpoint + "/redirect", { redirect: "error" }),
      /Unexpected redirect/,
    );
    assert.equal(requests.at(-1)?.followRedirects, false);
    const legacy = await iosFetch(`${endpoint}/service_info`, {
      headers: { Authorization: "Bearer test-admin" },
    });
    assert.equal(legacy.status, 401);
    await legacy.body?.cancel();
    assert.equal(requests.at(-1)?.apiToken, "");
    assert.equal(Object.hasOwn(requests.at(-1)!, "authorization"), false);
  } finally {
    if (previous) Object.defineProperty(globalThis, "window", previous);
    else Reflect.deleteProperty(globalThis, "window");
  }
});
