import assert from "node:assert/strict";
import test from "node:test";
import { UiError } from "../src/i18n.ts";
import { ReMeClient } from "../src/reme-client.ts";

for (const endpoint of [
  "https://reme.example",
  "http://192.168.1.10:2333",
  "http://reme.internal:2333",
]) {
  test(`administrator credentials stay scoped to ${endpoint}`, async () => {
    const credentials = { endpoint, token: "test-admin" };
    const signal = new AbortController().signal;
    const requests: RequestInit[] = [];
    const fetchRequest: typeof fetch = async (_url, options) => {
      requests.push(options!);
      return Response.json({}, { status: requests.length === 1 ? 200 : 401 });
    };

    await new ReMeClient(endpoint, fetchRequest).manage(
      { type: "backend", action: "status", credentials },
      signal,
    );
    assert.equal(
      new Headers(requests[0].headers).get("x-reme-admin-token"),
      "test-admin",
    );
    assert.equal(new Headers(requests[0].headers).get("authorization"), null);
    assert.equal(requests[0].redirect, "error");
    await assert.rejects(
      new ReMeClient("https://different.example", fetchRequest).manage(
        { type: "backend", action: "status", credentials },
        signal,
      ),
      (error) =>
        error instanceof UiError && error.key === "backendAuthRequired",
    );
    assert.equal(
      new Headers(requests[1].headers).get("x-reme-admin-token"),
      null,
    );
    assert.equal(new Headers(requests[1].headers).get("authorization"), null);
  });
}
