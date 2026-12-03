import { MemorySettings } from "./storage-fixture.ts";
import assert from "node:assert/strict";
import test from "node:test";
import { translator, UiError } from "../src/i18n.ts";
import { ReMeClient } from "../src/reme-client.ts";
import { readStream } from "../src/stream.ts";
import { ClientController } from "../src/controller.ts";
import { BrowserStorage } from "../src/browser-host.ts";
import { clientInfo, message, snapshot } from "./fixtures.ts";
import type { StreamChunk } from "../src/protocol.ts";

const tick = () => new Promise<void>((resolve) => setImmediate(resolve));
async function until(condition: () => boolean) {
  for (let i = 0; i < 100; i++) {
    if (condition()) return;
    await tick();
  }
  assert.fail("stream did not reach the expected state");
}

function connection() {
  let stream!: ReadableStreamDefaultController<Uint8Array>;
  let signal!: AbortSignal;
  const fetchRequest: typeof fetch = async (_url, init) => {
    signal = init!.signal!;
    return new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          stream = controller;
          signal.addEventListener(
            "abort",
            () => controller.error(signal.reason),
            { once: true },
          );
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } },
    );
  };
  return {
    client: new ReMeClient("http://fixture", fetchRequest),
    signal: () => signal,
    write: (value: string) => stream.enqueue(new TextEncoder().encode(value)),
  };
}

test("an unresponsive chat stream times out without replaying its request", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const wire = connection();
  const abort = new AbortController();
  const result = wire.client
    .stream("ask_agent", { query: "hello" }, abort.signal, () => {})
    .then(
      () => undefined,
      (error: unknown) => error,
    );
  try {
    await tick();
    t.mock.timers.tick(60_000);
    await tick();
    assert.equal(wire.signal().aborted, true);
    const error = await result;
    assert.ok(error instanceof UiError && error.key === "idleConnection");
  } finally {
    abort.abort();
    await result;
  }
});

for (const job of [
  "ask_agent",
  "watch_agent_session",
  "watch_proactive_overview",
] as const) {
  test(`${job} remains live through long waits with only SSE comments`, async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const wire = connection();
    const abort = new AbortController();
    const chunks: StreamChunk[] = [];
    const result = wire.client
      .stream(job, {}, abort.signal, (chunk) => chunks.push(chunk))
      .then(
        () => undefined,
        (error: unknown) => error,
      );
    try {
      await tick();
      for (let i = 0; i < 8; i++) {
        wire.write(": keep-alive\n\n");
        await tick();
        t.mock.timers.tick(15_000);
        await tick();
        assert.equal(wire.signal().aborted, false);
      }
      assert.deepEqual(chunks, []);
      wire.write("data:[DONE]\n\n");
      assert.equal(await result, undefined);
      assert.deepEqual(
        chunks.map((chunk) => chunk.chunk_type),
        ["done"],
      );
    } finally {
      abort.abort();
      await result;
    }
  });
}

test("malformed SSE is reported as a protocol error without exposing its payload", async () => {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(
        new TextEncoder().encode("data: internal server details\n\n"),
      );
      controller.close();
    },
  });
  await assert.rejects(
    readStream(stream, () => {}),
    (error: unknown) =>
      error instanceof UiError && error.key === "invalidStream",
  );
});

test("a locked instance resumes JSON and SSE calls only after a valid token", async (t) => {
  const endpoint = "https://reme.example";
  const storage = new BrowserStorage(endpoint, undefined, new MemorySettings());
  t.mock.method(storage, "flush", async () => {});
  const calls: string[] = [];
  const fetchRequest: typeof fetch = async (url, init) => {
    const path = new URL(String(url)).pathname;
    calls.push(path);
    if (new Headers(init?.headers).get("X-ReMe-API-Token") !== "valid")
      return new Response(null, { status: 401 });
    if (path === "/get_launch_config")
      return Response.json({
        success: true,
        answer: { cli_args: {}, env: {} },
      });
    if (path === "/get_client_info")
      return Response.json({ success: true, answer: clientInfo });
    if (path === "/watch_agent_session")
      return new Response(
        new ReadableStream({
          start(stream) {
            stream.enqueue(
              new TextEncoder().encode(
                `data:${JSON.stringify({ chunk_type: "data", chunk: snapshot() })}\n\n`,
              ),
            );
            init!.signal!.addEventListener("abort", () => stream.close(), {
              once: true,
            });
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } },
      );
    assert.equal(path, "/load_file");
    return Response.json({ success: true, answer: "note" });
  };
  const controller = new ClientController(
    storage,
    () => {},
    undefined,
    undefined,
    undefined,
    fetchRequest,
  );
  controller.start();
  try {
    await until(() => controller.state.connection === "locked");
    await assert.rejects(
      controller.workspace({ type: "load", path: "note.md" }),
    );
    assert.deepEqual(calls, ["/get_client_info"]);
    await assert.rejects(
      controller.updateConnection({
        type: "connection.add",
        endpoint,
        token: "wrong",
      }),
    );
    assert.equal(controller.state.connection, "locked");
    await controller.updateConnection({
      type: "connection.add",
      endpoint,
      token: "valid",
    });
    await until(() => controller.state.connection === "connected");
    assert.deepEqual(calls.slice(1, 3), [
      "/get_client_info",
      "/get_client_info",
    ]);
    assert.equal(
      (await controller.workspace({ type: "load", path: "note.md" })).answer,
      "note",
    );
  } finally {
    await controller.close();
  }
});

test("a rejected candidate leaves the current workspace, stream and credentials usable", async (t) => {
  const endpoint = "https://original.hf.space";
  const candidate = "https://other.hf.space";
  const storage = new BrowserStorage(endpoint, undefined, new MemorySettings());
  t.mock.method(storage, "flush", async () => {});
  let currentStream: AbortSignal;
  const fetchRequest: typeof fetch = async (url, init) => {
    const headers = new Headers(init?.headers);
    if (new URL(String(url)).origin === candidate) {
      assert.equal(headers.get("Authorization"), "Bearer wrong");
      assert.equal(headers.get("X-ReMe-API-Token"), null);
      return new Response(null, { status: 403 });
    }
    if (
      headers.get("Authorization") !== "Bearer first" ||
      headers.get("X-ReMe-API-Token") !== "instance"
    )
      return new Response(null, { status: 404 });
    if (String(url).endsWith("/get_client_info"))
      return Response.json({ success: true, answer: clientInfo });
    if (String(url).endsWith("/watch_agent_session")) {
      currentStream = init!.signal!;
      return new Response(
        new ReadableStream({
          start(stream) {
            stream.enqueue(
              new TextEncoder().encode(
                "data:" +
                  JSON.stringify({ chunk_type: "data", chunk: snapshot() }) +
                  "\n\n",
              ),
            );
            currentStream.addEventListener("abort", () => stream.close(), {
              once: true,
            });
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } },
      );
    }
    return Response.json({ success: true, answer: "still connected" });
  };
  const controller = new ClientController(
    storage,
    () => {},
    undefined,
    undefined,
    undefined,
    fetchRequest,
  );
  t.after(() => controller.close());
  controller.start();
  await until(() => controller.state.connection === "locked");
  await controller.updateConnection({
    type: "connection.add",
    endpoint,
    platformToken: "first",
    token: "instance",
  });
  await until(() => controller.state.connection === "connected");
  const activeStream = currentStream!;
  await assert.rejects(
    controller.updateConnection({
      type: "connection.add",
      endpoint: candidate,
      platformToken: "wrong",
    }),
    (error: unknown) =>
      error instanceof UiError && error.key === "cloudSpaceAccess",
  );
  assert.equal(storage.settings.endpoint, endpoint);
  assert.equal(controller.state.connection, "connected");
  assert.equal(activeStream.aborted, false);
  assert.equal(
    (await controller.workspace({ type: "load", path: "note.md" })).answer,
    "still connected",
  );
});

test("a completed authoritative reply wins a race with local stop and transport cleanup", async (t) => {
  const storage = new BrowserStorage();
  t.mock.method(storage, "flush", async () => {});
  const controller = new ClientController(storage, () => {});
  let receive!: (chunk: StreamChunk) => void;
  let release!: () => void;
  t.mock.method(ReMeClient.prototype, "call", async () => clientInfo);
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (
      job: string,
      _body: object,
      signal: AbortSignal,
      onChunk: (chunk: StreamChunk) => void,
    ) => {
      if (job === "watch_agent_session") {
        receive = onChunk;
        onChunk({ chunk_type: "data", chunk: snapshot() });
        await new Promise<void>((resolve) =>
          signal.addEventListener("abort", () => resolve(), { once: true }),
        );
      } else {
        assert.equal(job, "ask_agent");
        onChunk({
          chunk_type: "data",
          chunk: message({
            id: "reply",
            turn_id: "turn",
            completed: false,
            outcome: "running",
          }),
        });
        await new Promise<void>((resolve) => {
          release = resolve;
        });
        throw signal.reason;
      }
    },
  );
  controller.start();
  try {
    await until(() => controller.state.connection === "connected");
    const sending = controller.send("hello");
    await until(() => Boolean(release));
    controller.stopReply();
    receive({
      chunk_type: "data",
      chunk: snapshot([
        message({
          id: "reply",
          turn_id: "turn",
          content: "finished",
          outcome: "completed",
        }),
      ]),
    });
    release();
    await sending;
    assert.equal(controller.state.pending, null);
    assert.equal(controller.state.messages.at(-1)?.content, "finished");
    assert.equal(controller.state.messages.at(-1)?.error, undefined);
  } finally {
    release?.();
    await controller.close();
  }
});

test("a disconnected reply stops its spinner and can recover from a later session snapshot", async (t) => {
  const storage = new BrowserStorage();
  t.mock.method(storage, "flush", async () => {});
  const controller = new ClientController(storage, () => {});
  let receive!: (chunk: StreamChunk) => void;
  t.mock.method(ReMeClient.prototype, "call", async () => clientInfo);
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (
      job: string,
      _body: object,
      signal: AbortSignal,
      onChunk: (chunk: StreamChunk) => void,
    ) => {
      if (job === "watch_agent_session") {
        receive = onChunk;
        onChunk({ chunk_type: "data", chunk: snapshot() });
        await new Promise<void>((resolve) =>
          signal.addEventListener("abort", () => resolve(), { once: true }),
        );
      } else {
        onChunk({
          chunk_type: "data",
          chunk: message({
            id: "reply",
            turn_id: "turn",
            completed: false,
            outcome: "running",
          }),
        });
        throw new UiError("streamInterrupted");
      }
    },
  );
  controller.start();
  try {
    await until(() => controller.state.connection === "connected");
    await controller.send("hello");
    assert.equal(controller.state.pending?.outcome, "interrupted");
    assert.equal(controller.state.messages.at(-1)?.streaming, false);
    receive({
      chunk_type: "data",
      chunk: snapshot([
        message({
          id: "reply",
          turn_id: "turn",
          content: "recovered",
          outcome: "completed",
        }),
      ]),
    });
    assert.equal(controller.state.pending, null);
    assert.equal(controller.state.messages.at(-1)?.content, "recovered");
    assert.equal(controller.state.messages.at(-1)?.error, undefined);
  } finally {
    await controller.close();
  }
});

for (const outcome of ["completed", "failed", "interrupted"] as const) {
  test(`a partial native reply retains the provider error until an authoritative ${outcome} outcome`, async (t) => {
    const storage = new BrowserStorage();
    t.mock.method(storage, "flush", async () => {});
    const controller = new ClientController(storage, () => {});
    let receive!: (chunk: StreamChunk) => void;
    t.mock.method(ReMeClient.prototype, "call", async () => clientInfo);
    t.mock.method(
      ReMeClient.prototype,
      "stream",
      async (
        job: string,
        _body: object,
        signal: AbortSignal,
        onChunk: (chunk: StreamChunk) => void,
      ) => {
        if (job === "watch_agent_session") {
          receive = onChunk;
          onChunk({ chunk_type: "data", chunk: snapshot() });
          await new Promise<void>((resolve) =>
            signal.addEventListener("abort", () => resolve(), { once: true }),
          );
        } else {
          onChunk({
            chunk_type: "data",
            chunk: message({
              id: "partial",
              turn_id: "turn",
              completed: false,
              outcome: "running",
            }),
          });
          throw new Error("Provider rejected the request");
        }
      },
    );
    controller.start();
    try {
      await until(() => controller.state.connection === "connected");
      await controller.send("hello");
      assert.match(
        controller.state.messages.at(-1)?.error ?? "",
        /Provider rejected/,
      );
      const partial = message({
        id: "partial",
        turn_id: "turn",
        completed: true,
        content: "Partial output",
        outcome: null,
        error: null,
      });
      const input = message({
        id: "input",
        role: "user",
        turn_id: "turn",
        content: "hello",
        outcome: null,
      });
      const native = snapshot([input, partial]);
      native.activities = {
        Remy: {
          session_id: "session",
          turn_id: "turn",
          source: "chat",
          phase: "failed",
          tool: null,
          started_at: null,
        },
      };
      receive({ chunk_type: "data", chunk: native });
      assert.equal(controller.state.pending?.outcome, "failed");
      assert.match(
        controller.state.messages.at(-1)?.error ?? "",
        /Provider rejected/,
      );
      const error = outcome === "completed" ? null : "Native terminal error";
      receive({
        chunk_type: "data",
        chunk: snapshot([
          input,
          message({ ...partial, content: "Final result", outcome, error }),
        ]),
      });
      assert.equal(controller.state.pending, null);
      assert.equal(controller.state.messages.at(-1)?.content, "Final result");
      assert.equal(controller.state.messages.at(-1)?.error, error ?? undefined);
    } finally {
      await controller.close();
    }
  });
}

test("a private Space unlocks using only the platform token", async (t) => {
  const endpoint = "https://owner-reme.hf.space";
  const storage = new BrowserStorage(endpoint, undefined, new MemorySettings());
  t.mock.method(storage, "flush", async () => {});
  const fetchRequest: typeof fetch = async (_url, init) => {
    const headers = new Headers(init?.headers);
    assert.equal(headers.has("X-ReMe-API-Token"), false);
    if (headers.get("Authorization") !== "Bearer reader")
      return new Response(null, { status: 404 });
    return Response.json({ success: true, answer: clientInfo });
  };
  const controller = new ClientController(
    storage,
    () => {},
    undefined,
    undefined,
    undefined,
    fetchRequest,
  );
  controller.start();
  try {
    await until(() => controller.state.connection === "locked");
    await controller.updateConnection({
      type: "connection.add",
      endpoint,
      token: "",
      platformToken: "reader",
    });
  } finally {
    await controller.close();
  }
});

for (const target of ["Remy", "monitor"]) {
  test(`a dropped ask resumes the original request for ${target}`, async (t) => {
    const storage = new BrowserStorage();
    t.mock.method(storage, "flush", async () => {});
    const controller = new ClientController(storage, () => {});
    const task = snapshot([], "task-session", "monitor");
    task.agent.session_id = null;
    task.agent.status = "active";
    type Ask = {
      request_id: string;
      resume: boolean;
      agent_name?: string;
      run_id?: string;
      resume_turn_id?: string;
    };
    const attempts: Ask[] = [];
    t.mock.method(ReMeClient.prototype, "call", async (job: string) =>
      job === "list_agents"
        ? { items: [snapshot().agent, task.agent] }
        : {
            ...clientInfo,
            jobs: [...clientInfo.jobs, "cancel_agent_turn", "list_agents"],
          },
    );
    t.mock.method(
      ReMeClient.prototype,
      "stream",
      async (
        job: string,
        body: Ask,
        signal: AbortSignal,
        receive: (chunk: StreamChunk) => void,
      ) => {
        if (job === "watch_agent_session") {
          receive({
            chunk_type: "data",
            chunk: body.agent_name === "monitor" ? task : snapshot(),
          });
          await new Promise<void>((resolve) =>
            signal.addEventListener("abort", () => resolve(), { once: true }),
          );
          return;
        }
        attempts.push(body);
        if (!body.resume) {
          if (target === "monitor")
            receive({
              chunk_type: "data",
              chunk: message({
                session_id: "task-session",
                turn_id: "restored",
                content: "Partial",
                completed: false,
                outcome: null,
              }),
            });
          throw new UiError("streamInterrupted");
        }
        receive({
          chunk_type: "data",
          chunk: message({
            session_id: target === "monitor" ? "task-session" : "session",
            turn_id: "restored",
            content: "Done",
            outcome: "completed",
          }),
        });
      },
    );
    controller.start();
    try {
      await until(() => controller.state.connection === "connected");
      if (target === "monitor") {
        controller.selectAgent(target);
        await until(() => controller.state.taskRunId === task.agent.run_id);
        assert.equal(controller.state.sessionId, null);
      }
      const sending = controller.send("Hello");
      await until(() => controller.state.pending?.reconnecting === true);
      if (target === "monitor")
        assert.equal(controller.state.messages.at(-1)?.content, "Partial");
      await sending;
      assert.deepEqual(
        attempts.map((a) => a.resume),
        [false, true],
      );
      assert.ok(attempts[0].request_id);
      assert.equal(attempts[1].request_id, attempts[0].request_id);
      if (target === "monitor") {
        assert.ok(attempts.every((a) => a.run_id === task.agent.run_id));
        assert.equal(attempts[1].resume_turn_id, "restored");
      }
      assert.equal(controller.state.pending?.outcome, "completed");
    } finally {
      await controller.close();
    }
  });
}

test("a stop acknowledged on the reply stream preserves the session and interruption", async (t) => {
  const storage = new BrowserStorage();
  t.mock.method(storage, "flush", async () => {});
  const controller = new ClientController(storage, () => {});
  let cancel!: () => void;
  let requestId = "";
  t.mock.method(
    ReMeClient.prototype,
    "call",
    async (job: string, body: object) => {
      if (job === "get_client_info")
        return {
          ...clientInfo,
          jobs: [...clientInfo.jobs, "cancel_agent_turn"],
        };
      assert.equal(job, "cancel_agent_turn");
      assert.deepEqual(body, { agent_name: "Remy", request_id: requestId });
      cancel();
      return { request_id: requestId };
    },
  );
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (
      job: string,
      body: { request_id: string },
      signal: AbortSignal,
      receive: (chunk: StreamChunk) => void,
    ) => {
      if (job === "watch_agent_session") {
        receive({ chunk_type: "data", chunk: snapshot() });
        await new Promise<void>((resolve) =>
          signal.addEventListener("abort", () => resolve(), { once: true }),
        );
        return;
      }
      requestId = body.request_id;
      receive({ chunk_type: "reply_start", chunk: { request_id: requestId } });
      await new Promise<void>((resolve) => {
        cancel = resolve;
      });
      receive({
        chunk_type: "data",
        chunk: message({
          session_id: "",
          turn_id: null,
          outcome: "interrupted",
        }),
      });
    },
  );
  controller.start();
  try {
    await until(() => controller.state.connection === "connected");
    const sending = controller.send("Hello");
    await until(() => Boolean(cancel));
    assert.equal(controller.state.pending?.sessionId, "session");
    await controller.stopReply();
    await sending;
    assert.equal(controller.state.pending?.sessionId, "session");
    assert.equal(controller.state.pending?.outcome, "interrupted");
    assert.equal(
      controller.state.pending?.error,
      translator(controller.state.settings.language)("interrupted"),
    );
  } finally {
    await controller.close();
  }
});

test("manual reconnect wakes the subscription without replacing the conversation", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const storage = new BrowserStorage("https://reme.example");
  t.mock.method(storage, "flush", async () => {});
  const note = message({ content: "Keep the current conversation" });
  let subscriptions = 0;
  let disconnect = () => {};
  const fetchRequest: typeof fetch = async (url, init) => {
    if (new URL(String(url)).pathname === "/get_client_info")
      return Response.json({ success: true, answer: clientInfo });
    subscriptions++;
    return new Response(
      new ReadableStream({
        start(stream) {
          stream.enqueue(
            new TextEncoder().encode(
              `data:${JSON.stringify({ chunk_type: "data", chunk: snapshot([note]) })}\n\n`,
            ),
          );
          const close = () => stream.close();
          disconnect = () => {
            init?.signal?.removeEventListener("abort", close);
            stream.error(new Error("Offline"));
          };
          init?.signal?.addEventListener("abort", close, {
            once: true,
          });
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } },
    );
  };
  const controller = new ClientController(
    storage,
    () => {},
    undefined,
    undefined,
    undefined,
    fetchRequest,
  );
  controller.start();
  try {
    await until(() => controller.state.chatConnection === "connected");
    disconnect();
    await until(() => controller.state.chatConnection === "reconnecting");
    assert.equal(controller.state.connection, "connected");
    controller.reconnect();
    controller.reconnect();
    assert.equal(controller.state.activePage, "remy");
    assert.ok(
      controller.state.messages.some((m) => m.content === note.content),
    );
    await until(() => controller.state.chatConnection === "connected");
    assert.equal(subscriptions, 2);
  } finally {
    await controller.close();
  }
});
