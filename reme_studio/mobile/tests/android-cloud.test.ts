import assert from "node:assert/strict";
import test from "node:test";
import { ReMeClient } from "../../client/src/reme-client.ts";

test("Android uses the native transport for cloud gateways and streams data", async () => {
  const messages: Record<string, unknown>[] = [];
  let reads = 0;
  const android = {
    onmessage: null as null | ((event: { data: string }) => void),
    postMessage(input: string) {
      const message = JSON.parse(input);
      messages.push(message);
      const data =
        message.action === "request.open"
          ? { status: 200, contentType: "text/event-stream" }
          : { chunk: reads++ === 0 ? btoa("data:[DONE]\n\n") : null };
      queueMicrotask(() =>
        android.onmessage?.({
          data: JSON.stringify({ ...data, success: true, id: message.id }),
        }),
      );
    },
  };
  const previousDocument = Object.getOwnPropertyDescriptor(
    globalThis,
    "document",
  );
  Object.defineProperty(globalThis, "document", {
    configurable: true,
    value: { documentElement: { dataset: {} } },
  });
  const previous = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: { RemeAndroid: android },
  });
  try {
    const { mobileFetch } = await import("../src/native-bridge.ts");
    for (const endpoint of [
      "https://studio-owner-reme.api-inference.modelscope.net",
      "https://owner-reme.hf.space",
    ]) {
      messages.length = 0;
      reads = 0;
      const client = new ReMeClient(
        endpoint,
        mobileFetch,
        "reme",
        undefined,
        "platform",
      );
      await client.stream(
        "ask_agent",
        {},
        new AbortController().signal,
        () => {},
      );
      assert.equal(messages[0].platformAuthorization, "Bearer platform");
      assert.equal(messages[0].apiToken, "reme");
      assert.equal(messages[0].followRedirects, false);
      assert.ok(
        messages.some(
          (m) =>
            m.action === "request.read" &&
            m.requestId === messages[0].requestId,
        ),
      );
    }
  } finally {
    if (previousDocument)
      Object.defineProperty(globalThis, "document", previousDocument);
    else Reflect.deleteProperty(globalThis, "document");
    if (previous) Object.defineProperty(globalThis, "window", previous);
    else Reflect.deleteProperty(globalThis, "window");
  }
});
