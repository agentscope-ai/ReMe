import "./paper.js";
import { element, markdown, noteCard } from "./notes.js";

const views = {
  paper: ["PAPER SCOUT", "论文观察站", "持续关注 Agent、长期记忆与推理研究，记录值得阅读的工作和原文依据。"],
  news: ["NEWS WATCH · 模拟", "新闻追踪", "跟随一个示例事件，从最初报道、独立确认到后续修订。"],
  btc: ["BTC PILOT · 模拟", "BTC 模拟账户", "用一组固定的示例行情，回看持仓、交易和账户净值的变化。"],
};
const $ = (id) => document.getElementById(id);
const stories = [
  ["11:35 · 细节更新", "项目组补充评测范围", "示例项目公布了测试集构成。长文本部分只覆盖英文，早先关于多语言能力的判断需要收窄。"],
  ["10:18 · 独立确认", "公开代码与评测说明上线", "代码仓库与技术说明交叉确认了发布范围。相同新闻稿的转载没有重复计入确认。"],
  ["09:06 · 首次报道", "研究团队预告开放模型", "首条消息来自团队公告。缺少可复核的模型权重和评测说明，暂时保留为单一来源。"],
];
$("stories").append(...stories.map(([time, title, body]) => noteCard(time, title, markdown(body))));

// A fixed synthetic month. Valuation and fills use the same price series.
const start = Date.UTC(2026, 10, 1);
const hour = 3600000;
const orders = new Map([[24, 0.08], [240, -0.03], [480, 0.035]]);
const trades = [];
let cash = 10000;
let holding = 0;
const series = Array.from({ length: 721 }, (_, i) => {
  const price = Math.round(70000 + 12 * i + 1800 * Math.sin(i / 49) + 580 * Math.sin(i / 13));
  const size = orders.get(i);
  if (size) {
    cash -= size * price;
    holding += size;
    trades.push({ time: start + i * hour, price, size });
  }
  return { time: start + i * hour, price, equity: cash + holding * price };
});
const number = (n) => n.toLocaleString("en-US", { maximumFractionDigits: 2 });
const day = (value) => new Date(value).toISOString().slice(5, 10);
const last = series.at(-1);
$("holding").textContent = holding.toFixed(3) + " BTC";
$("cash").textContent = number(cash) + " USDT";
$("mark").textContent = number(last.price) + " USDT";
$("equity").textContent = number(last.equity);
for (const trade of trades.reverse()) {
  const row = element("li");
  row.append(element("time", day(trade.time) + " · UTC"), (trade.size > 0 ? "买入 " : "卖出 ") +
    Math.abs(trade.size) + " BTC · " + number(trade.price) + " USDT");
  $("trades").append(row);
}

let days = 30;
function chart() {
  const canvas = $("chart");
  if (!canvas.clientWidth) return;
  const points = series.slice(-(days * 24 + 1));
  const first = points[0];
  const change = 100 * (last.equity / first.equity - 1);
  $("return").textContent = (change >= 0 ? "+" : "") + change.toFixed(2) + "%";
  $("chart-from").textContent = day(first.time) + " UTC";
  $("chart-to").textContent = day(last.time) + " UTC";
  canvas.setAttribute("aria-label", days + " 日模拟净值，从 " + number(first.equity) + " 到 " + number(last.equity) + " USDT");
  const width = canvas.clientWidth, height = canvas.clientHeight, scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.strokeStyle = "#dce1d7";
  for (let i = 1; i <= 3; i++) {
    ctx.beginPath(); ctx.moveTo(0, i * height / 4); ctx.lineTo(width, i * height / 4); ctx.stroke();
  }
  const low = Math.min(...points.map((p) => p.equity));
  const high = Math.max(...points.map((p) => p.equity));
  ctx.beginPath();
  points.forEach((p, i) => {
    const x = width * i / (points.length - 1);
    const y = height - 10 - (height - 20) * (p.equity - low) / (high - low || 1);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#31694c"; ctx.lineWidth = 2; ctx.stroke();
  ctx.lineTo(width, height); ctx.lineTo(0, height); ctx.closePath();
  const gradient = ctx.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, "#77a78555"); gradient.addColorStop(1, "#77a78508");
  ctx.fillStyle = gradient; ctx.fill();
}
for (const button of document.querySelectorAll("[data-days]")) {
  button.onclick = () => {
    days = Number(button.dataset.days);
    for (const item of document.querySelectorAll("[data-days]")) item.setAttribute("aria-pressed", String(item === button));
    chart();
  };
}
new ResizeObserver(chart).observe($("chart"));

function select() {
  const hash = location.hash.slice(1);
  const view = Object.hasOwn(views, hash) ? hash : "paper";
  const [label, title, description] = views[view];
  $("hero-label").textContent = label;
  $("hero-title").textContent = title;
  $("hero-description").textContent = description;
  document.querySelector(".hero").dataset.view = view;
  document.title = title + " · ReMe Proactive Live";
  for (const tab of document.querySelectorAll(".tabs a")) {
    if (tab.hash === "#" + view) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  for (const name of Object.keys(views)) $(name).hidden = name !== view;
  $("footer-mode").textContent = view === "paper" ? "论文采集随服务持续运行" : "模拟数据 · 本地示例";
  if (view === "btc") chart();
}
// Keep task navigation at the top of the display instead of jumping to its panel.
document.querySelectorAll('a[href^="#"]').forEach((link) => link.addEventListener("click", (event) => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  if (location.hash !== link.hash) history.pushState(null, "", link.hash);
  select();
}));
window.addEventListener("hashchange", select);
window.addEventListener("popstate", select);
select();
