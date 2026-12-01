import assert from "node:assert/strict";
import test from "node:test";
import {
  speechPaths,
  replacementEndpoint,
  setupModelFields,
  validModelEffort,
  withCliValue,
  withEnvValue,
  type LaunchInput,
} from "../src/backend.ts";
import { UiError } from "../src/i18n.ts";
import { ReMeClient } from "../src/reme-client.ts";

for (const endpoint of [
  "https://reme.example",
  "http://192.168.1.10:2333",
  "http://reme.internal:2333",
]) {
  test(`API credentials stay scoped to ${endpoint}`, async () => {
    const token = "test-token";
    const signal = new AbortController().signal;
    const requests: RequestInit[] = [];
    const fetchRequest: typeof fetch = async (_url, options) => {
      requests.push(options!);
      return Response.json(
        { success: true },
        { status: requests.length === 1 ? 200 : 401 },
      );
    };

    await new ReMeClient(endpoint, fetchRequest, token).manage(
      { type: "backend", action: "get_launch_config" },
      signal,
    );
    assert.equal(
      new Headers(requests[0].headers).get("x-reme-api-token"),
      "test-token",
    );
    assert.equal(new Headers(requests[0].headers).get("authorization"), null);
    assert.equal(requests[0].redirect, "error");
    await assert.rejects(
      new ReMeClient("https://different.example", fetchRequest).manage(
        { type: "backend", action: "get_launch_config" },
        signal,
      ),
      (error) => error instanceof UiError && error.key === "apiTokenRequired",
    );
    assert.equal(
      new Headers(requests[1].headers).get("x-reme-api-token"),
      null,
    );
    assert.equal(new Headers(requests[1].headers).get("authorization"), null);
  });
}

test("the launch submitted by Studio preserves nested CLI overrides and secret references", async () => {
  const original: LaunchInput = {
    cli_args: {
      config: "proactive",
      jobs: { tts: { enabled: false } },
      plugins: ["example"],
    },
    env: { LLM_API_KEY: { keep: true } },
  };
  const settings = withEnvValue(
    withCliValue(original, "config", "proactive_cc"),
    "LLM_BASE_URL",
    "https://model.example",
  );
  assert.deepEqual(withCliValue(settings, "jobs.tts.enabled").cli_args, {
    config: "proactive_cc",
    plugins: ["example"],
  });
  assert.deepEqual(withEnvValue(settings, "LLM_API_KEY").env, {
    LLM_BASE_URL: "https://model.example",
  });
  assert.equal(original.cli_args.config, "proactive");
  const endpoint = "http://127.0.0.1:2333";
  const client = new ReMeClient(endpoint, async (url, options) => {
    assert.equal(String(url), endpoint + "/restart_service");
    assert.equal(
      new Headers(options?.headers).get("If-Match"),
      "running-instance",
    );
    assert.deepEqual(JSON.parse(String(options?.body)), settings);
    return Response.json({ success: true, answer: { accepted: true } });
  });
  await client.manage(
    {
      type: "backend",
      action: "restart_service",
      settings,
      runId: "running-instance",
    },
    new AbortController().signal,
  );
});

test("health checks follow the replacement listener without forwarding credentials", async () => {
  const endpoint = "https://reme.example";
  const changed = "https://reme.example:2444";
  const client = new ReMeClient(
    endpoint,
    async (url, options) => {
      assert.equal(String(url), changed + "/health_check");
      assert.equal(new Headers(options?.headers).get("x-reme-api-token"), null);
      assert.equal(new Headers(options?.headers).get("if-match"), "next");
      assert.equal(options?.credentials, "omit");
      return Response.json({ run_id: "next" });
    },
    "private",
  );
  const ready = await client.manage(
    {
      type: "backend",
      action: "health_check",
      runId: "next",
      endpoint: changed,
    },
    new AbortController().signal,
  );
  assert.equal(ready, true);
});

test("Studio maps preset fields and explicit custom speech bindings into CLI arguments", () => {
  const preset = {
    cli_args: { config: "proactive_cc" },
    env: { REME_MODEL_EFFORT: "minimal" },
  };
  assert.deepEqual(setupModelFields(preset), ["LLM_API_KEY"]);
  assert.equal(validModelEffort(preset, {}), false);
  assert.equal(
    validModelEffort(withCliValue(preset, "config", "proactive"), {}),
    true,
  );
  assert.deepEqual(speechPaths(preset).tts_voice, [
    "components.tts.default.voice",
  ]);
  const custom = withCliValue(preset, "config", "/etc/reme/custom.yaml");
  assert.deepEqual(speechPaths(custom).tts_model, []);
  assert.deepEqual(setupModelFields(custom), []);
  assert.equal(validModelEffort(custom, {}), true);
  const bound = withCliValue(
    withCliValue(custom, "jobs.tts.steps", [
      { backend: "tts_step", tts: "speaker" },
    ]),
    "components.tts.speaker.backend",
    "dashscope",
  );
  assert.deepEqual(speechPaths(bound).tts_model, [
    "components.tts.speaker.model",
  ]);
  assert.deepEqual(speechPaths(bound).asr_model, []);
});

test("replacement listeners support direct IPv6 access and reverse proxy URLs", () => {
  const first = { host: "::1", port: 2333 };
  assert.equal(
    replacementEndpoint("http://[::1]:2333", first, {
      host: "127.0.0.1",
      port: 2334,
    }).origin,
    "http://127.0.0.1:2334",
  );
  assert.equal(
    replacementEndpoint(
      "http://127.0.0.1:2333",
      { host: "127.0.0.1", port: 2333 },
      first,
    ).origin,
    "http://[::1]:2333",
  );
  assert.equal(
    replacementEndpoint("https://reme.example/app", first, {
      host: "0.0.0.0",
      port: 2334,
    }).href,
    "https://reme.example/app",
  );
});
