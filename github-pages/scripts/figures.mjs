// Shared drawing primitives for the standalone SVGs shipped in docs/figure.
export const figures = new Map();
const icons = {
  chart: "M-20-17v34h40M-12 5l9-10 8 5 14-16M9-16h10v10",
  bell: "M-17 11q4-5 4-13a13 13 0 1 1 26 0q0 8 4 13ZM-5 17q5 6 10 0M0-15v-4",
  terminal: "M-20-16h40v32h-40z M-12-6l6 6-6 6M1 6h10",
  logs: "M-17-19H8l9 9v29h-34z M8-19v10h9M-9-2h17M-9 6H4M-9 13H8",
  search: "M10 10l10 10M14-3a16 16 0 1 1-32 0 16 16 0 1 1 32 0M-9-3h14",
  folder: "M-21 14v-27q0-4 4-4h11l5 6h18q4 0 4 4v21q0 4-4 4h-34q-4 0-4-4zM-21-4h42M-5 6h10",
  stack: "M-21-9 0-20 21-9 0 2zM-21 0 0 11 21 0M-21 9 0 20 21 9",
  tag: "M-19-19h19l20 20-19 19-20-20zM-6-10a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  graph:
    "M-9-3 8-13M-9 3 8 13M-8 0a6 6 0 1 1-12 0 6 6 0 1 1 12 0M20-14a6 6 0 1 1-12 0 6 6 0 1 1 12 0M20 14a6 6 0 1 1-12 0 6 6 0 1 1 12 0",
  chat: "M-19-12q0-6 6-6h26q6 0 6 6v18q0 6-6 6H-3l-11 8v-8q-5 0-5-6zM-10-7h20M-10 1H3",
  shield: "M0-20l18 7v10q0 15-18 23-18-8-18-23v-10zM-8-1l6 6L9-6",
  db: "M-18-12a18 7 0 1 0 36 0 18 7 0 1 0-36 0M-18-12v24a18 7 0 0 0 36 0v-24M-18 0a18 7 0 0 0 36 0",
  agent: "M-14-13h28q6 0 6 6v17q0 6-6 6h-28q-6 0-6-6V-7q0-6 6-6M0-13v-7M-8-1v6M8-1v6M-24-2v7M24-2v7",
  inbox: "M-13-16h26l8 19v13h-42V3zM-21 3h13l3 6H5l3-6h13M0-9v9m-5-5 5 5 5-5",
  tree: "M-7-20H7v11H-7zM0-9V0M-14 8V0h28v8M-20 8h12v12h-12zM8 8h12v12H8z",
  head: "M-19-17h38v11h-38zM-17 4H15M-17 14H6",
  link: "M-6 9l-4 4a8 8 0 0 1-11-11l11-11a8 8 0 0 1 12 1M6-9l4-4a8 8 0 0 1 11 11L10 9a8 8 0 0 1-12-1M-8 6 8-6",
  check: "M19 0a19 19 0 1 1-38 0 19 19 0 1 1 38 0M-9 0l6 6L10-7",
};
const css = `
:root{--ink:#192e43;--sub:#485f75;--blue:#2659bc;--teal:#007568;--amber:#9b5307;--edge:#728ba4;--hair:#bdccdb}
@media(prefers-color-scheme:dark){:root{--ink:#edf4ff;--sub:#b9cbe0;--blue:#92baff;--teal:#67dfc9;--amber:#ffbe70;--edge:#829ab5;--hair:#465c76}}
text{text-rendering:geometricPrecision;font:600 24px -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;fill:var(--ink);text-anchor:middle}
.sub{font-size:20px;font-weight:450;fill:var(--sub)}
.mono{font:500 19px ui-monospace,Menlo,Consolas,monospace;fill:currentColor}
.cap{font-size:17px;font-weight:700;letter-spacing:1.9px;fill:currentColor}
.ink{color:var(--ink)}.blue{color:var(--blue)}.teal{color:var(--teal)}.amber{color:var(--amber)}.subtone{color:var(--sub)}
path,rect,circle{stroke-linejoin:round;stroke-linecap:round;fill:none;stroke:currentColor;stroke-width:2.4}
.icon{stroke-width:2.8}
.wire{stroke:var(--edge);stroke-width:2.25;marker-end:url(#arr)}
.rule{stroke:var(--hair);stroke-width:1.5}
.ghost{fill:currentColor;fill-opacity:.075;stroke:currentColor;stroke-opacity:.17;stroke-width:1.5}
.band{stroke:currentColor;stroke-opacity:.48;stroke-width:1.6;fill:currentColor;fill-opacity:.032}
.signal{display:none}
@media(prefers-reduced-motion:no-preference){.signal{display:inline;stroke-width:3;stroke-dasharray:12 88;opacity:0;animation:go 2.5s ease-in-out 2}
@keyframes go{0%{stroke-dashoffset:12;opacity:0}24%,70%{opacity:.95}100%{stroke-dashoffset:-87;opacity:0}}}
`;
const at = (x, y, body, c = "ink", s = 1) => `<g class="${c}" transform="translate(${x} ${y}) scale(${s})">${body}</g>`;
const t = (x, y, v, k = "", c = "ink", a = "middle") =>
  `<text x="${x}" y="${y}" class="${k} ${c}" style="text-anchor:${a}">${v}</text>`;
const rule = (d) => `<path d="${d}" class="rule"/>`;
const line = (d, c = "blue", pulse = true) =>
  `<path class="wire" d="${d}"/>` + (pulse ? `<path class="signal ${c}" pathLength="100" d="${d}"/>` : "");
const ico = (x, y, n, c = "blue", s = 1) => at(x, y, `<path class="icon" d="${icons[n]}"/>`, c, s);
const sym = (x, y, n, c = "blue", s = 1) =>
  at(
    x,
    y,
    `<rect class="ghost" x="-36" y="-36" width="72" height="72" rx="19"/><path class="icon" d="${icons[n]}"/>`,
    c,
    s,
  );
const node = (x, y, n, h, b, c = "blue", k = "sub") => sym(x, y, n, c) + t(x, y + 75, h) + t(x, y + 105, b, k, c);
const pair = (x, y, n, h, b, c = "blue", k = "sub") =>
  sym(x, y, n, c, 0.86) + t(x + 50, y - 3, h, "", "ink", "start") + t(x + 50, y + 26, b, k, c, "start");
const band = (x, y, w, h, c = "teal", r = 20) =>
  `<rect class="band ${c}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}"/>`;
const cap = (x, y, msg, c = "blue", a = "start") => t(x, y, msg, "cap", c, a);
function draw(file, title, desc, size, ...parts) {
  const [width, height] = Array.isArray(size) ? size : [960, size];
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title desc">
<title id="title">${title}</title>
<desc id="desc">${desc}</desc>
<defs><style>${css}</style><marker id="arr" markerUnits="userSpaceOnUse" orient="auto" markerWidth="16" markerHeight="16" refX="13" refY="8"><path d="M4 1l9 7-9 7" style="stroke:var(--edge);stroke-width:2"/></marker></defs>
${parts.join("\n")}
</svg>\n`;
  figures.set(file + ".svg", svg);
}

// Follow the data back to the agent, first from storage and then from the connectors.
// A 15-second sequence plays twice.
// Each cue is in seconds, relative to the same clock, including the second pass.
const timeline = {
  shell: 0.2, python: 3.05, sources: 7.2, merge: 8.05, compare: 8.9, read: 9.6,
  update: 10.9, share: 11.7, receive: 12.6, remind: 13.5,
};
const cue = (seconds) => `style="--at:${Number(seconds.toFixed(2))}s"`;
const pulse = (d, start, color) =>
  `<path class="pulse ${color}" pathLength="100" d="${d}" ${cue(start)}/>`;
const branch = (d, color) => `<path class="route ${color} branch" d="${d}"/>`;
const flow = (d, color, ...starts) =>
  `<path class="route ${color}" d="${d}"/>` + starts.map(start => pulse(d, start, color)).join("");
// Draw the shared segment once. Each pulse follows its entire path through the fork.
function fork(color, x, y, splitX, outputs) {
  const stem = `M${x} ${y}H${splitX}`;
  return branch(stem, color) + outputs.map(([d, start]) =>
    flow(`M${splitX} ${y}${d}`, color) + pulse(stem + d, start, color)
  ).join("");
}
const arrowhead = (color) =>
  `<marker id="tip-${color}" orient="auto-start-reverse" markerWidth="6" markerHeight="8" refX="5" refY="4">
    <path d="M1 1 5 4 1 7" class="tip ${color}"/>
  </marker>`;
const command = (y, action, color = "teal") =>
  t(116, y - 12, "reme " + action, "mono tool-name", color);
function source(y, icon, name) {
  const d = `M773 ${y}` + (y === 87 ? "H691" : `H747C715 ${y} 723 87 691 87`);
  return `<g class="source" ${cue(timeline.sources)}>` + sym(805, y, icon, "blue", 0.45) +
    t(839, y + 6, name, "label", "ink", "start") +
    branch(d, "blue") + pulse(d, timeline.sources + 0.12, "blue") + "</g>";
}

// Keep the two tools aligned. The cursor moves in line-height increments,
// leaving the example, including the Python indentation, intact when paused.
function toolPanel(tool, y, title, icon, lines) {
  const shell = tool === "shell";
  const height = shell ? 136 : 210;
  const baseline = shell ? 77 : 73;
  const step = shell ? 24 : 21;
  return `<g id="${tool}" transform="translate(0 ${y})" ${cue(timeline[tool] + 1.55)}>
    <rect class="frame" width="552" height="${height}" rx="15"/>
    <path class="tool-icon teal" d="${icon}"/>
    ${t(65, 34, title, "tool-title", "ink", "start")}
    ${rule("M20 51H532")}
    <g class="cursor" style="--rows:${lines.length};--travel:${step * lines.length}px">
      <rect x="9" y="${baseline - 16}" width="534" height="${step - 1}" rx="5"/>
      <rect x="9" y="${baseline - 14}" width="3" height="${step - 5}" rx="1.5"/>
    </g>
    ${lines.map((line, i) => t(20, baseline + i * step, line, "mono code", "ink", "start")).join("\n")}
  </g>`;
}

const shellPanel = toolPanel("shell", 0, "Linux-style shell", "M21 16L32 27 21 38M37 38H49", [
  'dir=<tspan class="blue">remefs://session/demo/mail-42</tspan>',
  '<tspan class="teal">cat</tspan> <tspan class="blue">"$dir/mon.md"</tspan>',
  `<tspan class="teal">grep</tspan> -rn <tspan class="blue">'^TODO '</tspan> <tspan class="blue">"$dir"</tspan>`,
]);
const pythonPanel = toolPanel("python", 154, "CodeAct", "M28 19L20 27 28 35M44 19L52 27 44 35M39 15L32 39", [
  'root = <tspan class="blue">"remefs://session/demo/mail-42"</tspan>',
  'mon = <tspan class="blue">f"{root}/mon.md"</tspan>',
  'tue = <tspan class="blue">f"{root}/tue.md"</tspan>',
  'hits = <tspan class="teal">reme.grep</tspan>(<tspan class="blue">"-h"</tspan>, <tspan class="blue">"^TODO "</tspan>, mon, tue)',
  "tasks = set(hits.splitlines())",
  '<tspan class="teal">for</tspan> task <tspan class="teal">in</tspan> sorted(tasks):',
  "    print(task)",
]);

draw(
  "reme-overview-animated",
  "ReMe: from memory infrastructure to a shared context layer",
  "AI agents query summaries with reme list_context and work with files on ReMeFS using reme shell and reme python. Data connectors bring in authorized session logs and optional financial news. Context Agents compare these inputs with notes on ReMeFS, update summaries and can send reminders to a personal assistant.",
  [1152, 480],
  `<style>
    /* Some Markdown views draw a light-scheme image over a dark editor. */
    :root{
      --ink:#38546f;--sub:#526a80;--blue:#2a5db3;--teal:#027366;--amber:#995304;
      --edge:#889eb4;--hair:#a7bacb;--context-line:#7597c6;--file-line:#539c96;
    }
    @media(prefers-color-scheme:dark){
      :root{
        --ink:#e3edf9;--sub:#a9bdd1;--blue:#85b5ff;--teal:#4edcc3;--amber:#ffbf69;
        --edge:#748ba6;--hair:#536c83;--context-line:#779ac9;--file-line:#52aaa2;
      }
    }
    .band{fill:none;stroke-opacity:.43}
    .route{stroke-width:1.65;marker-end:url(#tip-blue)}
    .route.teal{marker-end:url(#tip-teal)}
    .route.blue,.tip.blue{color:var(--context-line)}
    .route.teal,.tip.teal{color:var(--file-line)}
    .tip{stroke-width:1.1}
    .route.branch{marker-end:none}
    .exchange{stroke:var(--edge);marker-start:url(#tip-blue);marker-end:url(#tip-teal)}
    .ghost{fill-opacity:.09}
    .layer{font-size:21px;font-weight:700;fill:currentColor}
    .connectors{font-size:17px;font-weight:650;fill:currentColor}
    .agent-title{font-size:19px;font-weight:650}
    /* The tool titles render at 22px × 0.75 inside the file group. */
    .label{font-size:16.5px;font-weight:650}
    .sub{font-size:14px;font-weight:450}
    .frame{stroke:var(--hair);stroke-width:1.6}
    .tool-title{font-size:22px;font-weight:650}
    .tool-icon{stroke-width:3}
    .tool-name{font-size:15px}
    .tool-name,.code tspan{font-weight:600}
    .code{font-size:18px;white-space:pre}
    .code tspan{fill:currentColor}
    .dir,.root{font-size:20px}
    .root{font-weight:700}
    .file{font-size:19px}
    .backend{font-size:21px;fill:currentColor}
    .database{font-size:18px}
    .disk .icon{stroke-width:2.55}
    /* Match stroke widths and arrowheads inside the 0.75-scale file group. */
    .files .route{stroke-width:2.2}
    .pulse,.cursor,.hit,.orbit{opacity:0}
    .pulse{stroke-width:3;stroke-dasharray:15 3 1 105}
    .cursor rect,.hit{fill:var(--teal);stroke:none}
    .cursor rect:first-child,.hit{fill-opacity:.12}
    .orbit{stroke-dasharray:58 313;stroke-width:4}
    @media(max-width:600px){
      .sub{font-size:15px}
    }
    @media(prefers-reduced-motion:no-preference){
      /* All phases share one duration and iteration count. Delays only move the start. */
      .pulse,.cursor,.hit,.orbit,.bell,.frame,.source .ghost,.disk.active .ghost,.shared .ghost,.eyes{
        animation-duration:15s;animation-delay:var(--at,0s);animation-iteration-count:2;
      }
      .pulse{animation-name:send;animation-timing-function:linear}
      @keyframes send{
        0%{opacity:0;stroke-dashoffset:19}
        1%,5%{opacity:1}
        6%,100%{opacity:0;stroke-dashoffset:-100}
      }
      #shell .frame{animation-name:shellFocus}
      #python .frame{animation-name:pythonFocus}
      @keyframes shellFocus{1%,10%{stroke:var(--teal)}12%,100%{stroke:var(--hair)}}
      @keyframes pythonFocus{1%,19%{stroke:var(--teal)}21%,100%{stroke:var(--hair)}}
      .cursor{animation-timing-function:steps(var(--rows),end)}
      #shell .cursor{animation-name:shellScan}
      #python .cursor{animation-name:pythonScan}
      @keyframes shellScan{
        0%{transform:translateY(0)}
        .6%,10.4%{opacity:1}
        11%,100%{opacity:0;transform:translateY(var(--travel))}
      }
      @keyframes pythonScan{
        0%{transform:translateY(0)}
        .6%,19.4%{opacity:1}
        20%,100%{opacity:0;transform:translateY(var(--travel))}
      }
      .source .ghost,.shared .ghost,.disk.active .ghost{animation-name:accent}
      @keyframes accent{2%,5%{fill-opacity:.24}8%,100%{fill-opacity:.09}}
      .hit{animation-name:mark}
      @keyframes mark{1%,6%{opacity:1}8%,100%{opacity:0}}
      .orbit{animation-name:review}
      @keyframes review{
        0%{opacity:0;stroke-dashoffset:58}
        3%,16%{opacity:.9}
        20%,100%{opacity:0;stroke-dashoffset:-313}
      }
      .bell{transform-box:fill-box;transform-origin:50% 20%;animation-name:ring}
      @keyframes ring{1%,3%{transform:rotate(11deg)}2%,4%{transform:rotate(-8deg)}5%,100%{transform:none}}
      .eyes{transform-box:fill-box;transform-origin:center;animation-name:blink}
      @keyframes blink{1%{transform:scaleY(.15)}2%,100%{transform:scaleY(1)}}
    }
  </style>
  <defs>${arrowhead("blue")}${arrowhead("teal")}</defs>`,
  // The CLI paths carry the summary and command results back to the agent.
  at(42, 149, `<rect x="-19" y="-13" width="38" height="27" rx="8"/>
    <path d="M0-13V-20M-24-4V5M24-4V5"/>
    <path class="eyes" d="M-7-3V4M7-3V4" ${cue(timeline.receive + 0.95)}/>`, "blue", 1.2),
  t(0, 195, "AI Agents", "agent-title", "ink", "start"),
  flow("M193 55H62Q42 55 42 75V113", "blue", timeline.receive),
  command(55, "list_context", "blue"),
  branch("M193 241H62Q42 241 42 221", "teal"),
  pulse("M193 241H62Q42 241 42 221V209", timeline.shell + 3.05, "teal"),
  command(241, "shell"),
  flow("M193 384H62Q42 384 42 364V209", "teal", timeline.python + 4.35),
  command(384, "python"),

  // Keep both layers aligned to the right of the CLI commands.
  '<g transform="translate(96 0)">',
  band(105, 0.8, 950.2, 149.2, "blue"),
  t(580, 26, "Context Layer", "layer", "blue"),
  t(889, 24, "Data Connectors", "connectors", "blue"),
  source(48, "chat", "Codex sessions"),
  source(87, "logs", "Claude Code"),
  source(126, "chart", "Finance plugin"),
  flow("M691 87H632", "blue", timeline.merge),

  at(
    580,
    87,
    `<circle r="59" class="ghost"/>
    <circle r="59" stroke-opacity=".3"/>
    <circle r="59" class="orbit" ${cue(timeline.compare)}/>
    <path d="M-10 26H-24Q-30 26-30 20V-28Q-30-34-24-34H4L18-20V-10M4-33V-20H17M-20-12H1M-20-1H-9M-20 10H-10"/>
    <g class="teal"><circle cx="14" cy="13" r="18"/><path d="M27 26l11 11M6 13l6 6 11-12"/></g>`,
    "blue",
    0.68,
  ),
  fork("blue", 528, 87, 469, [
    ["C437 87 445 55 413 55H372", timeline.share],
    ["C437 87 445 119 413 119H372", timeline.remind],
  ]),
  `<g class="shared" ${cue(timeline.receive)}>` + sym(157, 55, "stack", "blue", 0.62) + "</g>",
  t(196, 52, "Shared context", "label", "ink", "start"),
  t(196, 73, "Notes &amp; sources", "sub", "subtone", "start"),
  `<g class="bell" ${cue(timeline.remind + 0.84)}>` + sym(157, 119, "bell", "amber", 0.62) + "</g>",
  t(196, 116, "Reminders", "label", "ink", "start"),
  t(196, 137, "Personal assistant", "sub", "subtone", "start"),

  '<path class="route exchange" d="M580 154V172"/>',
  pulse("M580 172V154", timeline.read, "blue"),
  pulse("M580 154V172", timeline.update, "teal"),
  band(105, 176, 950.2, 303.2, "teal"),
  // The frames and file tree share a baseline. Only Local is active in this example.
  at(
    130,
    190,
    [
      shellPanel,
      pythonPanel,
      fork("teal", 658, 178, 633, [
        ["Q611 178 611 156V90Q611 68 589 68H564", timeline.shell + 0.8],
        ["Q611 178 611 200V237Q611 259 589 259H564", timeline.python + 0.8],
      ]),

      '<g id="filesystem" transform="translate(670 0)">',
      '<rect class="frame" width="270" height="364" rx="15"/>',
      t(22, 38, "remefs://", "mono root", "teal", "start"),
      rule("M22 53V336H35M22 67H35M22 231H35M22 266H35M22 301H35M46 82V199H59M46 100H59M46 133H59M46 166H59"),
      t(43, 73, "global/", "mono dir", "ink", "start"),
      ...[timeline.read - 0.4, timeline.update + 0.5].map((start) =>
        `<rect class="hit" x="62" y="85" width="137" height="29" rx="6" ${cue(start)}/>`),
      ...["SUMMARY.md", "preferences.md", "profile.md", "DRAFT.md"].map((file, i) =>
        t(68, 106 + 33 * i, file, "mono file", "blue", "start"),
      ),
      ...[timeline.shell + 0.72, timeline.python + 0.72].map((start) =>
        `<rect class="hit" x="39" y="251" width="109" height="29" rx="6" ${cue(start)}/>`),
      ...["project/", "session/", "plugin/", "resource/"].map((dir, i) =>
        t(45, 237 + 35 * i, dir, "mono dir", "ink", "start"),
      ),
      "</g>",

      flow("M1050 58H1023Q1001 58 1001 80V156Q1001 178 979 178H952", "teal", timeline.shell, timeline.python),
      branch("M1050 178H979", "teal"),
      branch("M1050 298H1023Q1001 298 1001 276V200Q1001 178 979 178", "teal"),
      `<g class="disk active" ${cue(timeline.shell)}>` + sym(1104, 58, "folder", "teal", 0.9) + "</g>",
      t(1104, 114, "Local", "backend", "ink"),
      '<g class="disk">' + sym(1104, 178, "terminal", "teal", 0.9) + "</g>",
      t(1104, 234, "SSH/SFTP", "backend", "ink"),
      '<g class="disk">' + sym(1104, 298, "db", "teal", 0.9) + "</g>",
      t(1104, 354, "SQLite/Custom", "backend database", "ink"),
    ].join("\n"),
    "ink files",
    0.75,
  ),
  "</g>",
);

draw(
  "reme5/shell",
  "How a virtual shell pipeline runs",
  "Python parses the entire script and checks its permissions. Authorized data reaches Rust search and head operations through bounded pipes. Head can close its input early.",
  420,
  band(21, 16, 918, 66, "blue", 15),
  ico(56, 49, "terminal", "blue", 0.72),
  t(96, 56, "rg -n '^TODO ' remefs://project/mailer | head -n 1", "mono", "blue", "start"),
  cap(26, 132, "PYTHON"),
  cap(526, 132, "RUST OPERATIONS", "teal"),
  rule("M480 108V302"),
  node(107, 196, "tree", "Parse", "Syntax tree"),
  node(352, 196, "shield", "Preflight", "Scope &amp; options"),
  node(601, 196, "search", "Match", "rg", "teal", "mono"),
  node(843, 196, "head", "Select", "head -n 1", "teal", "mono"),
  line("M162 196H297"),
  line("M406 196H546"),
  line("M656 196H788", "teal"),
  t(722, 179, "Pipe", "mono", "subtone"),
  line("M843 323v18q0 12-12 12H613q-12 0-12-12v-18", "amber", false),
  t(721, 391, "Close input after one line", "mono", "amber"),
  cap(25, 356, "RESULT", "teal"),
  t(25, 391, "…/mon.md:2:TODO trace message 42", "mono", "teal", "start"),
);

draw(
  "reme5/storage",
  "The same paths across storage backends",
  "The file system narrows access to the authorized path. The storage adapter receives a root-relative path. Backend guarantees cover reads, writes and index snapshots.",
  402,
  cap(26, 37, "WORKSPACE"),
  cap(362, 37, "STORAGE CONTRACT", "teal"),
  cap(742, 37, "BACKENDS", "teal"),
  pair(59, 128, "shield", "FileSystem", "Path &amp; scope"),
  t(25, 209, "remefs://project/a.md", "mono", "blue", "start"),
  line("M258 126H333"),
  band(357, 69, 295, 202, "teal"),
  ico(397, 109, "folder", "teal", 0.72),
  t(431, 117, "BackendPath", "", "ink", "start"),
  t(505, 160, "project/a.md", "mono", "teal"),
  rule("M383 184H626"),
  t(505, 222, "stat · iterdir", "mono", "subtone"),
  t(505, 246, "read_bytes", "mono", "subtone"),
  line("M652 170H681Q699 170 699 152V113Q699 99 713 99H730", "teal"),
  line("M652 170H681Q699 170 699 188V228Q699 242 713 242H730", "teal"),
  pair(780, 99, "folder", "Files", "Local · SSH", "teal"),
  t(830, 150, "SFTP", "sub", "teal", "start"),
  pair(780, 242, "db", "SQLite", "Database", "teal"),
  rule("M25 306H935"),
  cap(25, 351, "SNAPSHOTS", "amber"),
  t(222, 351, "Exclusive create  ·  Atomic replace  ·  Conditional writes", "sub", "ink", "start"),
);

draw(
  "reme5/index",
  "Three note indexes and a context index",
  "Keyword search uses the Rust index. Tags and links are derived from notes. The file system plugin reads context from Markdown summaries.",
  404,
  cap(27, 37, "SOURCE FILES", "teal"),
  cap(490, 37, "DERIVED INDEXES", "blue"),
  cap(774, 37, "QUERY", "blue"),
  rule("M24 57H936"),
  pair(67, 173, "logs", "Markdown notes", "Body · tags · links", "teal"),
  pair(67, 342, "folder", "Saved summaries", "SUMMARY.md", "teal", "mono"),
  line("M332 173H359Q379 173 379 153V122Q379 102 399 102H436", "teal"),
  line("M332 173H436", "teal"),
  line("M332 173H359Q379 173 379 193V224Q379 244 399 244H436", "teal"),
  line("M332 342H436", "teal"),
  rule("M24 292H936"),
  ...[
    [102, "search", "Full text", "search"],
    [173, "tag", "Tags", "list_tags"],
    [244, "graph", "Links", "traverse"],
    [342, "chat", "Context", "list_context"],
  ].flatMap(([y, icon, name, query]) => [
    sym(480, y, icon, "blue", 0.7), t(530, y + 8, name, "", "ink", "start"),
    line(`M660 ${y}H740`, "blue"),
    t(774, y + 7, query, "mono", "blue", "start"),
  ]),
);

draw(
  "reme5/pipeline",
  "Two independent acknowledgements",
  "The connector saves normalized records, queues references and saves the source cursor. Each agent acknowledges only its own batch on valid completion.",
  445,
  cap(25, 35, "01   CAPTURE", "teal"),
  cap(532, 35, "02   PROCESS"),
  rule("M484 18V417"),
  node(111, 112, "logs", "JSONL", "Rust watcher", "teal"),
  node(349, 112, "folder", "Resource", "Saved turns", "teal"),
  node(608, 112, "inbox", "Inbox", "References"),
  node(848, 112, "agent", "Agent", "Read batch"),
  line("M167 112H293", "teal"),
  line("M405 112H552", "teal"),
  line("M664 112H792"),
  line("M848 237v47q0 18-18 18H626q-18 0-18-18v-47", "blue", false),
  t(729, 282, "completed", "mono", "blue"),
  line("M349 237v47q0 18-18 18H165", "teal", false),
  ico(122, 302, "check", "teal", 0.83),
  t(230, 282, "cursor", "mono", "teal"),
  t(230, 365, "Source progress"),
  t(230, 398, "After publishing references", "sub"),
  t(729, 365, "Batch progress"),
  t(729, 398, "Per agent, while still valid", "sub"),
);

draw(
  "reme5/request",
  "From a public request to a file",
  "CLI requests reach the HTTP service. HTTP and MCP check the Job’s expose flag and service permissions. A configured job selects a step, which uses the shared file system.",
  348,
  cap(24, 34, "CLIENTS"),
  cap(429, 34, "CONFIG", "blue", "middle"),
  cap(745, 34, "EXECUTION", "teal", "middle"),
  pair(57, 105, "terminal", "CLI / HTTP", "POST /jobs/shell", "blue", "mono"),
  pair(57, 245, "link", "MCP", "shell", "blue", "mono"),
  line("M306 105H316q18 0 18 18v35q0 17 17 17h24"),
  line("M306 245H316q18 0 18-18v-35q0-17 17-17h24"),
  node(429, 175, "stack", "Job", "shell", "blue", "mono"),
  node(639, 175, "shield", "Step", "fs_shell_step", "teal", "mono"),
  node(852, 175, "folder", "Component", "FileSystem", "teal", "mono"),
  line("M484 175H584"),
  line("M694 175H797", "teal"),
  t(429, 101, "Visibility", "sub"),
  t(639, 101, "Permissions", "sub"),
  t(852, 101, "File access", "sub"),
);

draw(
  "reme-filesystem-flow-animated",
  "One workspace for Shell and Python",
  "The virtual shell and the Python sandbox use the same authorized file system. Storage maps the workspace to local files, a remote directory or SQLite.",
  360,
  cap(24, 39, "FILE TOOLS"),
  cap(480, 39, "WORKSPACE", "teal", "middle"),
  cap(737, 39, "STORAGE", "teal"),
  pair(57, 128, "terminal", "Shell", "Virtual shell"),
  pair(57, 260, "tree", "Python", "WASI sandbox"),
  line("M247 128H285Q302 128 302 145V177Q302 194 319 194H347"),
  line("M247 260H285Q302 260 302 243V211Q302 194 319 194H347"),
  band(362, 92, 236, 204, "teal"),
  sym(480, 152, "shield", "teal"),
  t(480, 227, "ReMeFS"),
  t(480, 260, "Scoped paths", "sub"),
  line("M598 194H633Q650 194 650 177V145Q650 128 667 128H715", "teal"),
  line("M598 194H633Q650 194 650 211V243Q650 260 667 260H715", "teal"),
  pair(765, 128, "folder", "Files", "Local · SSH", "teal"),
  t(815, 180, "SFTP", "sub", "teal", "start"),
  pair(765, 260, "db", "SQLite", "Database", "teal"),
);

draw(
  "reme5/cover",
  "From a project query to its source",
  "A project query returns the summary and its directory. Use list_frontmatter to browse the related topics.",
  322,
  node(155, 68, "search", "list_context", "Project query"),
  line("M230 68H404"),
  node(480, 68, "folder", "path", "Memory directory", "teal"),
  line("M555 68H729", "teal"),
  node(805, 68, "logs", "list_frontmatter", "Browse topics", "teal"),
  band(100, 218, 760, 72, "teal"),
  t(480, 261, "remefs://project/mailer", "mono", "teal"),
);

draw(
  "reme5/files",
  "A Python file call inside ReMe",
  "Python calls the preloaded reme object in a WASI sandbox. The host checks the allowed operations and paths before reading from the shared file system.",
  342,
  cap(24, 41, "WASI SANDBOX"),
  cap(526, 41, "HOST", "teal"),
  rule("M480 20V231"),
  node(114, 110, "terminal", "Python", "User code"),
  line("M170 110H289"),
  node(345, 110, "link", "reme SDK", "reme.rg", "blue", "mono"),
  line("M401 110H555"),
  node(611, 110, "shield", "RemeBridge", "Commands", "teal"),
  line("M667 110H790", "teal"),
  node(846, 110, "folder", "ReMeFS", "Scoped paths", "teal"),
  rule("M25 256H935"),
  t(480, 303, 'reme.rg("-n", "^TODO ", "remefs://project/mailer").splitlines()', "mono", "teal"),
);

draw(
  "reme5/hub",
  "Three clients, one context query",
  "CLI, HTTP and MCP invoke the same public job when available. The response contains only visible items, with summaries and directory paths.",
  390,
  pair(58, 70, "terminal", "CLI", "reme list_context", "blue", "mono"),
  pair(58, 195, "link", "HTTP", "POST /jobs/list_context", "blue", "mono"),
  pair(58, 320, "graph", "MCP", "list_context", "blue", "mono"),
  line("M345 70H381Q402 70 402 91V174Q402 195 423 195H464"),
  line("M386 195H464"),
  line("M345 320H381Q402 320 402 299V216Q402 195 423 195H464"),
  node(531, 195, "shield", "list_context", "Scope checks"),
  line("M595 195H750", "teal"),
  node(819, 195, "logs", "Summaries", "When available", "teal"),
);

draw(
  "reme5/layers",
  "Two ways to write memory",
  "Ordinary agents work with project notes. When capture is enabled, a Context Agent reads references from its inbox and maintains a summary in the same workspace.",
  382,
  cap(25, 39, "DIRECT ACCESS"),
  cap(25, 232, "WITH CAPTURE ENABLED", "teal"),
  rule("M25 188H935"),
  pair(56, 110, "agent", "Agent", "Skill + CLI"),
  line("M243 110H326"),
  pair(378, 110, "terminal", "File tools", "Shell · Python"),
  line("M605 110H676"),
  pair(732, 110, "logs", "Notes", "project/", "blue", "mono"),
  pair(56, 305, "chat", "Session logs", "New turns", "teal"),
  line("M243 305H326", "teal"),
  pair(378, 305, "inbox", "Context Agent", "Inbox references", "teal"),
  line("M623 305H676", "teal"),
  pair(732, 305, "stack", "Summaries", "SUMMARY.md", "teal", "mono"),
);

draw(
  "reme5/plugins",
  "Connect sessions or domain events",
  "Harness connectors normalize session turns for the configured agents. Domain connectors feed messages to a domain agent that can write notes and request attention.",
  382,
  cap(25, 39, "SESSION LOGS"),
  cap(25, 232, "DOMAIN EVENTS", "teal"),
  rule("M25 188H935"),
  pair(56, 110, "chat", "Harness", "Log format"),
  line("M249 110H327"),
  pair(376, 110, "link", "Connector", "Normalize turns"),
  line("M608 110H654"),
  pair(701, 110, "agent", "Built-in agents", "Update summaries"),
  pair(56, 305, "stack", "Data source", "Business events", "teal"),
  line("M249 305H327", "teal"),
  pair(376, 305, "inbox", "Message inbox", "Queued items", "teal"),
  line("M608 305H654", "teal"),
  pair(701, 305, "agent", "Domain agent", "Notes and alerts", "teal"),
);

draw(
  "reme5/reminders",
  "A reminder needs a recipient",
  "An authorized Context Agent can record evidence and request attention. A personal agent reads the reminder. A connected client handles delivery and receipts.",
  345,
  node(112, 105, "agent", "Context Agent", "Review evidence"),
  line("M171 105H295"),
  node(353, 105, "inbox", "Reminder", "Pending", "amber"),
  line("M412 105H537", "amber"),
  node(596, 105, "chat", "Personal agent", "Read reminder", "teal"),
  line("M655 105H778", "teal", false),
  node(837, 105, "check", "Client", "Handle delivery", "teal"),
  rule("M25 255H935"),
  cap(25, 305, "RECEIPTS", "amber"),
  t(223, 305, "Agent read    /    Delivered    /    User read", "mono", "subtone", "start"),
);

draw(
  "reme5/scopes",
  "Three built-in memory agents",
  "Authorized session turns can reach separate inboxes. Session, project and global agents work independently. Projects require a directory mapping.",
  366,
  pair(354, 65, "chat", "Session evidence", "Authorized turns"),
  line("M480 117V184"),
  line("M480 117V122Q480 139 462 139H161Q143 139 143 157V184"),
  line("M480 117V122Q480 139 498 139H800Q818 139 818 157V184"),
  node(143, 232, "logs", "Session", "auto_memory", "teal", "mono"),
  node(480, 232, "folder", "Project", "auto_project", "teal", "mono"),
  node(818, 232, "stack", "Global", "auto_dream", "teal", "mono"),
);

// Each index illustration follows one query from the mailer workspace.
draw(
  "reme5/full_text",
  "From a term to a passage",
  "Rust finds candidate files in the inverted index and ranks them. Python checks the source bytes and reads the original line.",
  376,
  cap(28, 39, "QUERY"),
  cap(363, 39, "RUST  /  RANK", "teal", "middle"),
  cap(807, 39, "PYTHON  /  READ", "blue", "middle"),
  node(100, 128, "search", "accepted", "Search term"),
  band(215, 72, 296, 188, "teal"),
  t(363, 113, "Inverted index"),
  t(363, 148, "Term → file → lines", "sub"),
  rule("M239 170H487"),
  t(363, 205, "Coverage + BM25", "mono", "teal"),
  t(363, 236, "Top candidates", "sub"),
  node(610, 128, "logs", "tue.md", "Candidate", "teal"),
  node(835, 128, "shield", "Verify content", "Read passage"),
  line("M147 128H204"),
  line("M521 128H560", "teal"),
  line("M659 128H785", "teal"),
  rule("M28 288H932"),
  cap(28, 338, "EVIDENCE", "teal"),
  t(179, 338, "[1-1] The server accepted mail 42 before the client timed out.", "mono", "ink", "start"),
);

draw(
  "reme5/tags",
  "Match any tag or require all tags",
  "Both notes have the mail tag. Only Tuesday has the retry tag. The union contains both files and the intersection contains only Tuesday.",
  368,
  cap(30, 39, "MEMORY_TAGS"),
  cap(540, 39, "TAG MATCH", "teal"),
  pair(60, 117, "logs", "mon.md", "mail", "blue", "mono"),
  pair(60, 246, "logs", "tue.md", "mail, retry", "blue", "mono"),
  rule("M266 68V302"),
  sym(365, 180, "tag", "teal"),
  t(365, 254, "mail + retry", "mono", "teal"),
  line("M413 180H441Q459 180 459 162V121Q459 103 477 103H516", "teal"),
  line("M413 180H441Q459 180 459 198V239Q459 257 477 257H516", "teal"),
  band(533, 62, 397, 95, "blue"),
  band(533, 215, 397, 95, "teal"),
  t(602, 103, "any", "mono", "blue"),
  t(602, 133, "Union", "sub"),
  t(790, 117, "mon.md + tue.md"),
  t(602, 256, "all", "mono", "teal"),
  t(602, 286, "Intersection", "sub"),
  t(790, 270, "tue.md"),
);

draw(
  "reme5/links",
  "One link, two ways to follow it",
  "The stored link points from links.md to tue.md. Start at links.md to follow it forward or start at tue.md to look up its backlinks.",
  392,
  cap(480, 38, "MARKDOWN LINK", "teal", "middle"),
  node(132, 112, "logs", "links.md", "Citing note"),
  node(828, 112, "logs", "tue.md", "Evidence", "teal"),
  t(480, 93, "[See Tuesday](tue.md)", "mono", "teal"),
  line("M185 112H775", "teal"),
  t(480, 157, "Stored direction", "sub"),
  rule("M28 250H932"),
  t(132, 297, "links.md", "mono", "blue"),
  t(828, 297, "tue.md", "mono", "teal"),
  line("M204 290H345"),
  t(480, 297, "forward", "mono", "blue"),
  line("M615 290H756"),
  t(132, 357, "links.md", "mono", "blue"),
  t(828, 357, "tue.md", "mono", "teal"),
  line("M756 350H615", "teal"),
  t(480, 357, "backward", "mono", "teal"),
  line("M345 350H204", "teal"),
);

draw(
  "reme5/context",
  "Read a session summary",
  "The directory identifies the session. The Markdown body supplies the summary. Only readable, nonempty summaries are listed.",
  376,
  cap(28, 39, "SESSION SOURCES"),
  cap(480, 39, "CONTEXT INDEX", "teal", "middle"),
  cap(706, 39, "LIST_CONTEXT"),
  pair(59, 123, "chat", "Directory", "codex/mail-42", "blue", "mono"),
  pair(59, 266, "logs", "Summary", "SUMMARY.md", "blue", "mono"),
  line("M285 123H300Q318 123 318 141V177Q318 195 336 195H354"),
  line("M285 266H300Q318 266 318 248V213Q318 195 336 195H354"),
  band(365, 89, 230, 212, "teal"),
  sym(480, 147, "link", "teal"),
  t(480, 220, "harness", "mono", "teal"),
  t(480, 252, "+ session_id", "mono", "teal"),
  line("M606 195H623Q641 195 641 177V141Q641 123 659 123H690", "teal"),
  line("M606 195H623Q641 195 641 213V248Q641 266 659 266H690", "teal"),
  t(706, 118, "Directory", "", "ink", "start"),
  t(706, 153, "path", "mono", "amber", "start"),
  t(706, 259, "Markdown body", "", "ink", "start"),
  t(706, 294, "summary", "mono", "teal", "start"),
);

// The two lines total thirteen bytes. The cursor stops immediately after the first newline.
draw(
  "reme5/stream",
  "Where head stops reading",
  "The Python driver feeds thirteen bytes to head. Rust consumes the first six including the newline. The rest remain unconsumed. Finish returns exit status zero.",
  398,
  cap(30, 38, "PYTHON   /   FEED", "blue"),
  t(930, 39, "13 input bytes", "sub", "ink", "end"),
  ...Array.from("first↵second↵", (char, i) => {
    const x = 30 + i * 70;
    const color = i < 6 ? "teal" : "subtone";
    return band(x, 67, 60, 65, color, 12) + t(x + 30, 108, char, "", color);
  }),
  '<path class="teal" d="M30 149v8q0 6 6 6h398q6 0 6-6v-8"/>',
  t(235, 196, "6 consumed", "mono", "teal"),
  '<path class="rule" d="M450 149v8q0 6 6 6h468q6 0 6-6v-8"/>',
  t(690, 196, "7 unread", "mono", "subtone"),
  rule("M30 227H930"),
  cap(30, 268, "RUST   /   HEAD", "teal"),
  cap(700, 268, "FINISH", "blue"),
  pair(65, 332, "head", "One line", "count = 1", "teal", "mono"),
  line("M258 332H328", "teal"),
  pair(386, 332, "logs", "First line", 'b"first\\n"', "teal", "mono"),
  line("M600 332H666", "teal"),
  pair(725, 332, "check", "Complete", "status = 0", "blue", "mono"),
);

draw(
  "reme5/packages",
  "Three packages behind a Shell request",
  "The application framework dispatches the shell Job. ReMe checks scope and reads storage. Its driver gives the Rust engine authorized bytes to process.",
  468,
  cap(26, 36, "PACKAGE", "blue"),
  cap(350, 36, "RESPONSIBILITY", "blue"),
  cap(700, 36, "SHELL EXAMPLE", "blue"),
  rule("M26 58H934"),
  ...[
    [121, "blue", "stack", "reme-app", "app/src", "Dispatch a Job", "Caller and lifecycle", "shell"],
    [254, "teal", "shield", "reme-ai", "reme/", "Check file access", "Steps and storage", "fs_shell_step"],
    [387, "amber", "head", "reme-engine", "engine/src", "Process bytes", "Bounded streams", "head"],
  ].flatMap(([y, color, icon, pkg, path, heading, detail, example]) => [
    pair(61, y, icon, pkg, path, color, "mono"),
    t(350, y - 4, heading, "", "ink", "start"),
    t(350, y + 27, detail, "sub", "subtone", "start"),
    band(696, y - 27, 235, 54, color, 13),
    t(814, y + 7, example, "mono", color),
  ]),
  line("M61 164V211"),
  line("M61 297V344", "teal"),
);

draw(
  "reme5/batch",
  "Two ways for a project inbox to become eligible",
  "Five references for one project qualify at 10:25. With only four references, an oldest arrival at 10:00 reaches the one-hour threshold at 11:00. These times mark eligibility, not publication.",
  380,
  cap(25, 36, "PROJECT INBOX", "teal"),
  t(935, 37, "Default thresholds", "sub", "ink", "end"),
  ...[[118, "By count", 5, "10:25", "teal"], [237, "By age", 4, "11:00", "blue"]].flatMap(
    ([y, label, count, atTime, c]) => [
      t(25, y + 7, label, "", "ink", "start"),
      rule(`M207 ${y}H${count === 5 ? 452 : 844}`),
      ...Array.from({ length: 4 }, (_, i) => {
        const x = 208 + [0, 5, 12, 18][i] * 11.2;
        return `<circle cx="${x}" cy="${y}" r="8.5" class="${c}" style="fill:currentColor"/>`;
      }),
      t(208, y - 26, "10:00", "mono", "subtone"),
      sym(count === 5 ? 488 : 880, y, "check", c, 0.9),
      t(count === 5 ? 488 : 880, y + 57, atTime, "mono", c),
      t(count === 5 ? 546 : 822, y - 25, count === 5 ? "5 references" : "1 hour", "sub", "ink", count === 5 ? "start" : "end"),
    ],
  ),
  rule("M25 316H935"),
  t(480, 355, "Eligible for processing   →   Agent review   →   Optional update", "sub"),
);
