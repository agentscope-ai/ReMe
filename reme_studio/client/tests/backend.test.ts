import assert from "node:assert/strict";
import test from "node:test";
import {
  agentPreset,
  agentPresets,
  speechPaths,
  replacementEndpoint,
  setupModelFields,
  withAgentPreset,
  withCliValue,
  withEnvValue,
  type LaunchInput,
} from "../src/backend.ts";
import { UiError } from "../src/i18n.ts";
import { connectionEndpoint, connectionMode } from "../src/settings.ts";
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
    const fetchRequest: typeof fetch = async (url, options) => {
      assert.equal(new URL(String(url)).pathname, "/service_info");
      assert.deepEqual(JSON.parse(String(options?.body)), {
        fields: ["launch_config"],
      });
      requests.push(options!);
      return Response.json(
        {
          success: true,
          answer: {
            launch_config: {
              cli_args: { config: "studio" },
              env: {},
              run_id: "worker",
            },
          },
        },
        { status: requests.length === 1 ? 200 : 401 },
      );
    };

    const launch = await new ReMeClient(endpoint, fetchRequest, token).manage(
      { type: "backend", action: "get_launch_config" },
      signal,
    );
    assert.deepEqual(launch, {
      answer: { cli_args: { config: "studio" }, env: {} },
      metadata: { run_id: "worker" },
    });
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
    cli_args: { config: "studio" },
    env: { REME_MODEL_EFFORT: "minimal" },
  };
  assert.deepEqual(setupModelFields(preset), ["LLM_API_KEY"]);
  assert.deepEqual(speechPaths(preset).tts_voice, [
    "components.tts.default.voice",
  ]);
  const custom = withCliValue(preset, "config", "/etc/reme/custom.yaml");
  assert.deepEqual(speechPaths(custom).tts_model, []);
  assert.deepEqual(setupModelFields(custom), []);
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

test("selecting a Harness preset replaces a conflicting backend override and preserves other launch settings", () => {
  const custom: LaunchInput = {
    cli_args: {
      config: "/etc/reme/custom.yaml",
      workspace_dir: "/workspace",
      components: { agent_wrapper: { default: { backend: "codex" } } },
      jobs: { tts: { enabled: false } },
    },
    env: { LLM_API_KEY: { keep: true } },
  };
  assert.equal(agentPreset(custom), undefined);
  const [preset] = agentPresets;
  const next = withAgentPreset(custom, preset);
  assert.equal(agentPreset(next), preset);
  assert.deepEqual(next, {
    cli_args: {
      config: "studio",
      workspace_dir: "/workspace",
      jobs: custom.cli_args.jobs,
    },
    env: custom.env,
  });
  const aligned = withCliValue(
    custom,
    "components.agent_wrapper.default.backend",
    "agentscope",
  );
  assert.equal(
    withAgentPreset(aligned, preset).cli_args.components,
    aligned.cli_args.components,
  );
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

test("ModelScope credentials are restricted to one HTTPS Studio API endpoint", async () => {
  const requests: {
    url: string;
    headers: Headers;
    redirect?: RequestRedirect;
  }[] = [];
  const fetchRequest: typeof fetch = async (input, init) => {
    requests.push({
      url: String(input),
      headers: new Headers(init?.headers),
      redirect: init?.redirect,
    });
    return Response.json({ success: true });
  };
  const signal = new AbortController().signal;
  const cloud = "https://studio-owner-reme.api-inference.modelscope.net";
  const client = new ReMeClient(
    cloud,
    fetchRequest,
    "reme-key",
    undefined,
    "platform-key",
  );
  await client.call("service_info", {}, signal);
  assert.equal(requests[0].headers.get("Authorization"), "Bearer platform-key");
  assert.equal(requests[0].headers.get("X-ReMe-API-Token"), "reme-key");
  assert.equal(requests[0].redirect, "error");
  for (const endpoint of [
    "http://studio-owner-reme.api-inference.modelscope.net",
    cloud + ".example",
    cloud + ":8443",
    "https://owner-reme.ms.show",
    "https://owner-reme.hf.space.example.org",
    "http://owner-reme.hf.space",
    "https://user@owner-reme.hf.space",
  ]) {
    await new ReMeClient(
      endpoint,
      fetchRequest,
      "reme-key",
      undefined,
      "platform-key",
    ).call("service_info", {}, signal);
    assert.equal(requests.at(-1)?.headers.has("authorization"), false);
  }
  await client.manage(
    {
      type: "backend",
      action: "health_check",
      endpoint: "https://studio-other.api-inference.modelscope.net",
      runId: "new",
    },
    signal,
  );
  assert.equal(requests.at(-1)?.headers.has("authorization"), false);
});

test("a hosted workspace reports a rejected API origin separately from a missing platform token", async () => {
  const detail = "Cross-origin API request";
  const client = new ReMeClient("https://owner-reme.ms.show", async () =>
    Response.json({ detail }, { status: 403 }),
  );
  await assert.rejects(
    client.call("service_info", {}, new AbortController().signal),
    { message: detail },
  );
});

test("private HF lookup prompts for credentials; public Spaces use only the instance token", async () => {
  const endpoint = "https://owner-reme.hf.space";
  let locked = false;
  const gate = new ReMeClient(
    endpoint,
    async () => new Response(null, { status: 404 }),
    "",
    () => {
      locked = true;
    },
  );
  const signal = new AbortController().signal;
  await assert.rejects(gate.call("service_info", {}, signal));
  assert.equal(locked, true);
  for (const token of ["", "private-read"]) {
    const client = new ReMeClient(
      endpoint,
      async (_url, init) => {
        const headers = new Headers(init?.headers);
        assert.equal(headers.get("X-ReMe-API-Token"), "instance");
        assert.equal(
          headers.get("Authorization"),
          token ? "Bearer private-read" : null,
        );
        assert.equal(init?.redirect, "error");
        return Response.json({ success: true, answer: 42 });
      },
      "instance",
      undefined,
      token,
    );
    assert.equal(await client.call("service_info", {}, signal), 42);
  }
});

test("restart polling retains same-origin platform cookies and scopes platform tokens", async () => {
  const endpoint = "https://owner-reme.hf.space";
  const client = new ReMeClient(
    endpoint,
    async (url, init) => {
      const current = String(url).startsWith(endpoint + "/");
      assert.equal(init?.credentials, current ? "same-origin" : "omit");
      assert.equal(
        new Headers(init?.headers).get("Authorization"),
        current ? "Bearer reader" : null,
      );
      return Response.json({ run_id: "new" });
    },
    "",
    undefined,
    "reader",
  );
  for (const target of [endpoint, "https://other.hf.space"]) {
    assert.equal(
      await client.manage(
        {
          type: "backend",
          action: "health_check",
          endpoint: target,
          runId: "new",
        },
        new AbortController().signal,
      ),
      true,
    );
  }
});

test("connection modes preserve custom URLs and restrict cloud tokens to platform roots", () => {
  for (const [port, url] of [
    ["2333", "http://127.0.0.1:2333"],
    ["80", "http://127.0.0.1"],
  ]) {
    assert.equal(connectionEndpoint("local", port), url);
    assert.equal(connectionMode(url), "local");
  }
  for (const value of ["0", "65536", "1e2", "2.5", ""])
    assert.throws(() => connectionEndpoint("local", value));
  for (const url of [
    "https://127.0.0.1",
    "http://127.0.0.1:2333/api",
    "http://[::1]:2333",
    "https://team-demo.hf.space/api",
  ]) {
    assert.equal(connectionMode(url), "selfHosted");
    assert.equal(connectionEndpoint("selfHosted", url), url);
  }
  const web = "https://owner-demo.ms.show";
  assert.equal(connectionMode(web), "modelscope");
  assert.equal(connectionEndpoint("modelscope", web, web), web);
  assert.equal(
    connectionEndpoint("modelscope", web, ""),
    "https://studio-owner-demo.api-inference.modelscope.net",
  );
  assert.throws(() => connectionEndpoint("huggingface", web));
  assert.throws(() => connectionEndpoint("modelscope", web + ".example"));
  for (const [mode, url] of [
    ["modelscope", "https://studio-test.api-inference.modelscope.net"],
    ["huggingface", "https://team-demo.hf.space"],
  ] as const) {
    assert.equal(connectionMode(url), mode);
    assert.equal(connectionEndpoint(mode, url + "/"), url);
    for (const bad of [url + "/v1", url + ".example", "http://127.0.0.1"])
      assert.throws(() => connectionEndpoint(mode, bad));
  }
});

test("a private ModelScope restart keeps the saved credentials and can reconnect", async () => {
  const replies = [
    Response.json({ Code: "FunctionNotFound" }, { status: 404 }),
    Response.json({ ErrorCode: "DomainNameNotFound" }, { status: 404 }),
    Response.json({ success: true, answer: "ready" }),
    Response.json({ detail: "Access denied" }, { status: 403 }),
  ];
  const denied: UiError[] = [];
  const client = new ReMeClient(
    "https://studio-example-reme.api-inference.modelscope.net",
    async (_url, options) => {
      assert.equal(
        new Headers(options?.headers).get("Authorization"),
        "Bearer saved",
      );
      return replies.shift()!;
    },
    "",
    (error) => denied.push(error),
    "saved",
  );
  const info = () =>
    client.call("service_info", {}, new AbortController().signal);
  for (let attempt = 0; attempt < 2; attempt++) {
    await assert.rejects(
      info(),
      (error) => error instanceof UiError && error.key === "httpError",
    );
    assert.equal(denied.length, 0);
  }
  assert.equal(await info(), "ready");
  await assert.rejects(
    info(),
    (error) => error instanceof UiError && error.key === "cloudSpaceAccess",
  );
  assert.equal(denied.length, 1);
});
