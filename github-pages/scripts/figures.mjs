// Shared drawing primitives for the standalone SVGs shipped in docs/figure.
export const figures = new Map();
const icons = {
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
:root{--ink:#192e43;--sub:#485f75;--blue:#2659bc;--teal:#007568;--amber:#9b5307;--edge:#91a6b7;--hair:#bccad7}
@media(prefers-color-scheme:dark){:root{--ink:#edf4ff;--sub:#b9cbe0;--blue:#92baff;--teal:#67dfc9;--amber:#ffbe70;--edge:#829ab5;--hair:#465c76}}
text{font:600 24px -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;fill:var(--ink);text-anchor:middle}
.sub{font-size:19px;font-weight:450;fill:var(--sub)}
.mono{font:500 19px ui-monospace,Menlo,Consolas,monospace;fill:currentColor}
.cap{font-size:16px;font-weight:700;letter-spacing:2.2px;fill:currentColor}
.ink{color:var(--ink)}.blue{color:var(--blue)}.teal{color:var(--teal)}.amber{color:var(--amber)}.subtone{color:var(--sub)}
path,rect,circle{stroke-linejoin:round;stroke-linecap:round;fill:none;stroke:currentColor;stroke-width:2.4}
.icon{stroke-width:2.8}
.wire{stroke:var(--edge);stroke-width:2;marker-end:url(#arr)}
.rule{stroke:var(--hair);stroke-width:1.5}
.ghost{fill:currentColor;fill-opacity:.065;stroke:none}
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
    `<rect class="ghost" x="-36" y="-36" width="72" height="72" rx="21"/><path class="icon" d="${icons[n]}"/>`,
    c,
    s,
  );
const node = (x, y, n, h, b, c = "blue", k = "sub") => sym(x, y, n, c) + t(x, y + 75, h) + t(x, y + 105, b, k, c);
const pair = (x, y, n, h, b, c = "blue", k = "sub") =>
  sym(x, y, n, c, 0.86) + t(x + 50, y - 3, h, "", "ink", "start") + t(x + 50, y + 26, b, k, c, "start");
const band = (x, y, w, h, c = "teal", r = 20) =>
  `<rect class="band ${c}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}"/>`;
const cap = (x, y, msg, c = "blue", a = "start") => t(x, y, msg, "cap", c, a);
function draw(file, title, desc, H, ...parts) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 ${H}" role="img" aria-labelledby="title desc">
<title id="title">${title}</title>
<desc id="desc">${desc}</desc>
<defs><style>${css}</style><marker id="arr" markerUnits="userSpaceOnUse" orient="auto" markerWidth="16" markerHeight="16" refX="13" refY="8"><path d="M4 1l9 7-9 7" style="stroke:var(--edge);stroke-width:2"/></marker></defs>
${parts.join("\n")}
</svg>\n`;
  figures.set(file + ".svg", svg);
}

// A single notebook anchors the two independent paths.
draw(
  "reme-overview-animated",
  "One workspace, two ways to build memory",
  "An agent edits notes directly. With capture enabled, a Context Agent maintains overviews from authorized sessions. Search and context queries both lead back to files.",
  390,
  cap(25, 37, "INPUT"),
  cap(480, 37, "REME FILE SYSTEM", "teal", "middle"),
  cap(692, 37, "LOOKUP"),
  pair(57, 117, "terminal", "Agent tools", "Shell · Python"),
  pair(57, 270, "chat", "Session logs", "Context Agent"),
  line("M259 117H352"),
  line("M259 270H352"),
  line("M605 117H665", "teal"),
  line("M605 270H665", "teal"),
  at(
    480,
    187,
    '<path class="ghost" d="M-94-109h177q10 0 10 10v213q0 10-10 10H-94Z"/><path d="M-92-109H81q12 0 12 12v199q0 12-12 12H-92q-12 0-12-12V-97q0-12 12-12ZM-91 115v9H81q12 0 12-12M-77-109v222M-113-73h19m-19 42h19m-19 42h19m-19 42h19m-19 42h19M-52-45H60M-52-30h77M-52-2h109M-52 14h70M-52 30h98M-52 46h63M-52 62h81"/><path style="fill:currentColor" d="M37 79h23v55l-12-10-11 10Z"/>',
    "teal",
  ),
  t(485, 120, "remefs://", "mono", "teal"),
  pair(721, 117, "search", "search", "Text &amp; tags", "teal"),
  pair(721, 270, "stack", "list_context", "Summaries", "teal"),
  rule("M25 345H935"),
  t(480, 377, "Local     ·     SQLite     ·     SSH     ·     SFTP", "mono", "subtone"),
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
  t(222, 351, "Exclusive create  ·  Atomic replace  ·  Version checks", "sub", "ink", "start"),
);

draw(
  "reme5/index",
  "Three note indexes and a context index",
  "Keyword search uses the Rust index. Tags and links are derived from notes. Both presets support context lookup from Markdown summaries.",
  403,
  cap(25, 37, "NOTES   /   BOTH PRESETS", "teal"),
  cap(662, 37, "CONTEXT   /   BOTH PRESETS", "blue"),
  rule("M643 19V380"),
  node(107, 116, "search", "Full text", "Rust · BM25", "teal"),
  node(321, 116, "tag", "Tags", "memory_tags", "teal", "mono"),
  node(532, 116, "graph", "Links", "Backlinks", "teal"),
  line("M107 245v20q0 14 14 14H254q14 0 14 14v9", "teal"),
  line("M321 245V302", "teal"),
  line("M532 245v20q0 14-14 14H388q-14 0-14 14v9", "teal"),
  node(797, 116, "chat", "Context", "list_context", "blue", "mono"),
  line("M797 245V302"),
  t(321, 340, "Markdown notes"),
  t(321, 372, "Body · frontmatter · references", "sub"),
  t(797, 340, "Overviews"),
  t(797, 372, "SUMMARY.md", "sub"),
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
  "CLI requests reach the HTTP service. HTTP and MCP are filtered by exposure and permissions. A configured job selects a step, which uses the shared file system.",
  348,
  cap(24, 34, "CLIENTS"),
  cap(429, 34, "CONFIG", "blue", "middle"),
  cap(745, 34, "EXECUTION", "teal", "middle"),
  pair(57, 105, "terminal", "CLI / HTTP", "POST /shell", "blue", "mono"),
  pair(57, 245, "link", "MCP", "reme_shell", "blue", "mono"),
  line("M266 105H284q18 0 18 18v35q0 17 17 17h56"),
  line("M266 245H284q18 0 18-18v-35q0-17 17-17h56"),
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
  t(480, 261, "remefs://project/mailer/", "mono", "teal"),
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
  node(345, 110, "link", "reme SDK", "iter_grep", "blue", "mono"),
  line("M401 110H555"),
  node(611, 110, "shield", "RemeBridge", "Allowed methods", "teal"),
  line("M667 110H790", "teal"),
  node(846, 110, "folder", "ReMeFS", "Scoped paths", "teal"),
  rule("M25 256H935"),
  t(480, 303, 'reme.iter_grep("^TODO ", "remefs://project/mailer")', "mono", "teal"),
);

draw(
  "reme5/hub",
  "Three clients, one context query",
  "CLI, HTTP and MCP invoke the same public job when available. The response contains only visible items, with summaries and directory paths.",
  390,
  pair(58, 70, "terminal", "CLI", "reme list_context", "blue", "mono"),
  pair(58, 195, "link", "HTTP", "POST /list_context", "blue", "mono"),
  pair(58, 320, "graph", "MCP", "reme_list_context", "blue", "mono"),
  line("M345 70H381Q402 70 402 91V174Q402 195 423 195H464"),
  line("M345 195H464"),
  line("M345 320H381Q402 320 402 299V216Q402 195 423 195H464"),
  node(531, 195, "shield", "list_context", "Scope checks"),
  line("M595 195H750", "teal"),
  node(819, 195, "logs", "Overviews", "When available", "teal"),
);

draw(
  "reme5/layers",
  "Two ways to write memory",
  "Ordinary agents work with project notes. When capture is enabled, a Context Agent reads references from its inbox and maintains an overview in the same workspace.",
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
  pair(701, 110, "agent", "Built-in agents", "Update overviews"),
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
  node(480, 232, "folder", "Project", "auto-project", "teal", "mono"),
  node(818, 232, "stack", "Global", "auto-dream", "teal", "mono"),
);

// Each index illustration follows one query from the mailer workspace.
draw(
  "reme5/full_text",
  "From a term to a passage",
  "Rust finds candidate files in the inverted index and ranks them. Python verifies the file version and reads the original line.",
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
  node(835, 128, "shield", "Verify version", "Read passage"),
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
