import { element, formatTime, markdown, noteCard } from "./notes.js";

const $ = (id) => document.getElementById(id);
const actions = {
  event_admitted: "论文资料已入箱", input_claimed: "开始处理论文资料",
  input_released: "资料已退回队列", input_processed: "输入已处理",
  record_committed: "阅读手记已提交", notification_prepared: "提醒已登记",
  notification_delivered: "提醒已送达 Remy", reminder_sent: "Remy 已发出提醒",
  run_completed: "本轮已完成", run_failed: "本轮执行失败",
};
const waits = {
  paused: "已暂停", stopped: "已停止", retry_backoff: "等待重试",
  cooldown: "等待下一轮", execution_wait: "等待工具响应", waiting_input: "等待新论文",
};
let overview, epoch, revision;
let timeline = [];
let pages = [null];
let nextCursor = null;
let recordsRequest;
let subscription;

function connection(online, label) {
  $("connection").dataset.state = online ? "online" : "offline";
  $("connection").textContent = label;
}

function showStatus() {
  const agent = overview.agents.find((item) => item.agent_name === "paper");
  const feed = overview.sources.find((item) => item.source_id === "preset:paper_feed");
  const issue = agent?.error ? "本轮执行异常，请查看服务日志。" : feed?.last_error ? "最近一次采集异常。" :
    Object.keys(overview.errors || {}).length ? "部分运行信息暂时不可读。" : "";
  $("activity").textContent = agent?.active_run ? "正在研读" : waits[agent?.waiting_reason] ||
    (agent?.status === "active" ? "正在处理" : agent?.status === "error" ? "运行异常" : "等待调度");
  $("pending").textContent = agent == null ? "—" : String(overview.event_inbox.waiting_count);
  $("completed").textContent = formatTime(agent?.last_completed_at);
  $("schedule").textContent = feed?.enabled === false ? "采集已暂停" :
    feed?.schedule === "0 * * * *" ? "每小时整点" : feed?.schedule || "—";
  $("runtime-error").hidden = !issue;
  $("runtime-error").textContent = issue || "";
  const rows = timeline.map((item) => {
    const li = element("li");
    li.append(element("time", formatTime(item.time)), item.label);
    return li;
  });
  $("events").replaceChildren(...(rows.length ? rows : [element("li", "尚无运行动态")]));
}

function snapshotTimeline(state) {
  const rows = [];
  for (const item of state.event_inbox.items) {
    if (item.received_at) rows.push({ time: item.received_at, label: actions.event_admitted });
    if (item.consume_ts) rows.push({ time: item.consume_ts, label: actions.input_processed });
  }
  for (const item of state.reminders) rows.push({ time: item.delivered_at, label: actions.reminder_sent });
  return rows.sort((a, b) => Date.parse(b.time) - Date.parse(a.time)).slice(0, 8);
}

function applyEvent(event) {
  if (event.type === "heartbeat") return;
  if (event.type === "snapshot") {
    overview = event.overview;
    timeline = snapshotTimeline(overview);
    epoch = event.epoch;
    revision = event.revision;
    connection(true, "实时连接");
    loadRecords();
  } else if (event.type === "update") {
    if (!overview || event.epoch !== epoch || event.previous_revision !== revision) {
      throw new Error("总览版本已变化");
    }
    for (const { collection, id, value } of event.changes) {
      if (collection === "agents" || collection === "sources") {
        const key = collection === "agents" ? "agent_name" : "source_id";
        overview[collection] = overview[collection].filter((item) => item[key] !== id);
        if (value) overview[collection].push(value);
      } else if (collection === "event_inbox" && value) {
        overview.event_inbox = value;
      } else if (collection === "errors") {
        if (value) overview.errors[id] = value;
        else delete overview.errors[id];
      }
    }
    revision = event.revision;
    for (const action of event.transitions) {
      if (actions[action.type]) timeline.unshift({ time: action.occurred_at, label: actions[action.type] });
    }
    timeline.length = Math.min(timeline.length, 8);
    if (pages.length === 1 && event.transitions.some((action) => action.type === "record_committed")) loadRecords();
  } else return;
  showStatus();
}

async function watch(signal) {
  const response = await fetch("/watch_proactive_overview", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ agent_names: ["paper"] }), signal,
  });
  if (response.status === 401 || response.status === 403) {
    connection(false, "访问受限");
    $("activity").textContent = "无法读取状态";
    return false;
  }
  if (!response.ok || !response.headers.get("content-type")?.includes("text/event-stream")) {
    throw new Error("状态订阅不可用");
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      pending += value;
      const frames = pending.split(/\r?\n\r?\n/);
      pending = frames.pop();
      for (const frame of frames) {
        const data = frame.split(/\r?\n/).filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart()).join("\n");
        if (!data) continue;
        if (data === "[DONE]") return;
        const chunk = JSON.parse(data);
        if (chunk.chunk_type === "error") throw new Error("状态订阅中断");
        if (chunk.chunk_type === "data") applyEvent(chunk.chunk);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

async function connect(controller) {
  let delay = 1000;
  while (!controller.signal.aborted) {
    try {
      if (await watch(controller.signal) === false) return;
    } catch {
      if (controller.signal.aborted) return;
    }
    if (controller.signal.aborted) return;
    if ($("connection").dataset.state === "online") delay = 1000;
    connection(false, "离线 · 正在重连");
    $("activity").textContent = "状态待同步";
    await new Promise((resolve) => setTimeout(resolve, delay));
    delay = Math.min(15000, delay * 2);
  }
}

async function loadRecords() {
  recordsRequest?.abort();
  const request = new AbortController();
  recordsRequest = request;
  $("older").hidden = true;
  $("newer").hidden = pages.length === 1;
  $("retry-records").hidden = true;
  try {
    const response = await fetch("/list_paper_records", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ before: pages.at(-1) }), signal: request.signal,
    });
    if (!response.ok) throw new Error("无法读取记录");
    const envelope = await response.json();
    if (!envelope.success) throw new Error("记录暂时不可用");
    if (recordsRequest !== request) return;
    const expanded = new Set(Array.from($("records").querySelectorAll("details[open]"), (note) => note.dataset.id));
    const cards = envelope.answer.records.map((record) => {
      if (record.unavailable) return noteCard(formatTime(record.committed_at), "原记录暂不可读",
        element("p", "本轮已提交，原文件已移走或无法读取。"));
      const heading = record.markdown.match(/^#{1,3}[ \t]+(.+)(?:\n|$)/);
      const title = heading?.[1] || record.message || "本轮阅读记录";
      const body = heading ? record.markdown.slice(heading[0].length) : record.markdown;
      const content = markdown(body.trim() || record.message || "本轮没有更多正文。");
      if (record.truncated) content.append(element("p", "此处展示正文的前 32,000 个字符。", "muted"));
      const card = noteCard(formatTime(record.committed_at), title, content);
      card.dataset.id = record.id;
      card.open = expanded.has(record.id);
      return card;
    });
    if (!cards.length) {
      const empty = element("div", null, "empty");
      empty.append(element("strong", "尚无阅读手记"), "论文任务提交本轮记录后，会在这里显示。");
      cards.push(empty);
    }
    $("records").replaceChildren(...cards);
    nextCursor = envelope.answer.next_cursor;
    $("older").hidden = !nextCursor;
  } catch {
    if (request.signal.aborted) return;
    $("records").replaceChildren(element("p", "暂时无法读取阅读手记。", "empty"));
    $("retry-records").hidden = false;
  }
}

$("older").onclick = () => { if (nextCursor) { pages.push(nextCursor); loadRecords(); } };
$("newer").onclick = () => { if (pages.length > 1) { pages.pop(); loadRecords(); } };
$("retry-records").onclick = loadRecords;
window.addEventListener("pageshow", () => {
  subscription = new AbortController();
  loadRecords();
  connect(subscription);
});
window.addEventListener("pagehide", () => {
  subscription?.abort();
  recordsRequest?.abort();
});
