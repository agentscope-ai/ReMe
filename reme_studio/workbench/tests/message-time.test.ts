import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import { dayCaption, messageDay, messageTime } from "../src/time.ts";
import { displayMessages } from "../../client/src/messages.ts";
import { emptyReply, reduceReply } from "../../client/src/transcript.ts";
import { message } from "../../client/tests/fixtures.ts";
import type { PendingTurn } from "../../client/src/protocol.ts";
import { initialStudioState } from "../../client/src/controller.ts";
import { defaultSettings } from "../../client/src/settings.ts";

function inTimezone(zone: string, run: () => void) {
  const previous = process.env.TZ;
  process.env.TZ = zone;
  try {
    run();
  } finally {
    if (previous === undefined) delete process.env.TZ;
    else process.env.TZ = previous;
  }
}

test("one instant formats in the device timezone with a precise accessible date", () => {
  inTimezone("Asia/Shanghai", () => {
    const time = messageTime("2026-12-06T16:05:09Z", "zh")!;
    assert.equal(time.short, "00:05");
    assert.equal(time.dateTime, "2026-12-06T16:05:09.000Z");
    assert.match(time.full, /2026年12月7日/);
    assert.match(time.full, /00:05:09/);
    assert.match(time.full, /GMT\+08:00/);
    assert.equal(messageDay(time.dateTime), "2026-12-07");
  });
  inTimezone("America/New_York", () => {
    assert.equal(messageTime("2026-12-06T16:05:09Z", "en")?.short, "11:05");
    assert.equal(messageDay("2026-12-06T16:05:09Z"), "2026-12-06");
  });
  for (const value of [
    null,
    undefined,
    "",
    "invalid",
    "2026-12-07",
    "2026-12-07T09:41:00",
    "2026-02-30T09:41:00Z",
  ])
    assert.equal(messageTime(value, "zh"), null);
});

test("day separators respect midnight, year boundaries and daylight saving", () => {
  inTimezone("Asia/Shanghai", () => {
    const messageDate = new Date("2026-12-31T23:58:00+08:00");
    const before = new Date("2026-12-31T23:59:00+08:00");
    const after = new Date("2027-01-01T00:01:00+08:00");
    assert.match(dayCaption(messageDate, "zh", before), /^今天/);
    assert.match(dayCaption(messageDate, "zh", after), /^昨天.*2026/);
    assert.match(
      dayCaption(new Date("2025-12-31T23:58:00+08:00"), "en", after),
      /2025/,
    );
  });
  inTimezone("America/New_York", () => {
    assert.match(
      dayCaption(
        new Date("2026-03-08T00:30:00-05:00"),
        "en",
        new Date("2026-03-09T00:15:00-04:00"),
      ),
      /^Yesterday/,
    );
  });
});

test("stream updates retain authoritative timestamps and never fabricate dates for old history", () => {
  const pending: PendingTurn = {
    id: "request",
    sessionId: "session",
    query: "question",
    streaming: true,
    createdAt: "2026-12-07T01:41:00Z",
    assistantCreatedAt: "2026-12-07T01:42:00Z",
  };
  const project = (reply = emptyReply()) =>
    displayMessages(
      { sessionId: "session", messages: [], pending, reply },
      undefined,
      "zh",
    );
  const first = project();
  assert.equal(first[0].createdAt, pending.createdAt);
  assert.equal(first[1].createdAt, pending.assistantCreatedAt);
  const native = message({
    created_at: "2026-12-07T01:42:01Z",
    turn_id: "turn",
    content: "answer",
  });
  const reply = reduceReply(emptyReply(), {
    chunk_type: "data",
    chunk: native,
  });
  assert.equal(project(reply)[1].createdAt, native.created_at);
  pending.streaming = false;
  assert.equal(project(reply)[1].createdAt, native.created_at);
  const [old] = displayMessages(
    {
      sessionId: "session",
      messages: [message({ created_at: null })],
      pending: null,
    },
    undefined,
    "zh",
  );
  assert.equal(old.createdAt, null);
});

test("desktop and mobile render times for users, replies, reminders and incomplete messages", async () => {
  const server = await createServer({
    configFile: false,
    root: fileURLToPath(new URL("../../", import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  try {
    const { HostContext } = await server.ssrLoadModule(
      "/workbench/src/host.ts",
    );
    const state = initialStudioState({ ...defaultSettings, language: "zh" });
    state.sessionId = "session";
    state.messages = [
      {
        id: "question",
        role: "user",
        source: "chat",
        createdAt: "2026-12-06T01:41:00Z",
      },
      {
        id: "answer",
        role: "assistant",
        source: "chat",
        createdAt: "2026-12-06T01:42:00Z",
      },
      {
        id: "reminder",
        role: "assistant",
        source: "proactive",
        createdAt: "2026-12-07T02:06:00Z",
      },
      {
        id: "streaming",
        role: "assistant",
        source: "chat",
        createdAt: "2026-12-07T02:07:00Z",
      },
      { id: "unknown", role: "assistant", source: "chat", createdAt: null },
    ].map((item) => ({
      ...item,
      role: item.role as "user" | "assistant",
      source: item.source as "chat" | "proactive",
      content: item.id,
      completed: item.id !== "streaming",
      streaming: item.id === "streaming",
      status: null,
    }));
    for (const platform of ["desktop", "mobile"]) {
      const { default: Chat } = await server.ssrLoadModule(
        `/workbench/src/${platform}/chat.tsx`,
      );
      inTimezone("Asia/Shanghai", () => {
        const html = renderToStaticMarkup(
          createElement(
            HostContext.Provider,
            { value: {} },
            createElement(Chat, {
              state,
              draft: "",
              onDraft() {},
              active: true,
              canClearContext: false,
              clearDialogOpen: false,
              onClearDialogChange() {},
            }),
          ),
        );
        assert.equal((html.match(/class="message-footer"/g) ?? []).length, 5);
        assert.equal((html.match(/class="message-time"/g) ?? []).length, 4);
        assert.equal((html.match(/class="conversation-day"/g) ?? []).length, 2);
        assert.match(html, />09:41<\/time>/);
        assert.match(html, />09:42<\/time>/);
        assert.match(html, />10:06<\/time>/);
        assert.match(html, />10:07<\/time>/);
        assert.match(html, /class="message-time-unknown">时间未知/);
        assert.match(html, /aria-label="[^"]*GMT\+08:00/);
        assert.match(html, /dateTime="2026-12-06"/i);
      });
    }
  } finally {
    await server.close();
  }
});
