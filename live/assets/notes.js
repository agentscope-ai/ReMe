// Render the subset of Markdown used by research notes using DOM text nodes.
export function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function inline(parent, text) {
  const tokens = /\[([^\]\n]+)\]\(([^)\s]+)\)|\*\*([^*\n]+)\*\*|\x60([^\x60\n]+)\x60|(https?:\/\/[^\s<>()，。；]+)/gu;
  let cursor = 0;
  for (const match of text.matchAll(tokens)) {
    parent.append(text.slice(cursor, match.index));
    if (match[3]) parent.append(element("strong", match[3]));
    else if (match[4]) parent.append(element("code", match[4]));
    else {
      const link = match[2] || match[5];
      const label = match[1] || link;
      if (/^https?:\/\//i.test(link)) {
        const a = element("a", label);
        a.href = link;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        parent.append(a);
      } else parent.append(label);
    }
    cursor = match.index + match[0].length;
  }
  parent.append(text.slice(cursor));
}

export function markdown(text) {
  const body = element("div", null, "note-body");
  let list = null;
  let code = null;
  for (const line of text.split(/\r?\n/)) {
    if (/^\s*\x60{3}/.test(line)) {
      if (code) code = null;
      else {
        code = element("pre");
        body.append(code);
      }
      list = null;
    } else if (code) code.append(line + "\n");
    else if (!line.trim()) list = null;
    else {
      const item = line.match(/^\s*([-*+]|\d+\.)\s+(.*)/);
      if (item) {
        const tag = /^\d/.test(item[1]) ? "ol" : "ul";
        if (list?.localName !== tag) {
          list = element(tag);
          body.append(list);
        }
        const li = element("li");
        inline(li, item[2]);
        list.append(li);
      } else {
        list = null;
        const heading = line.match(/^#{1,6}\s+(.+)/);
        const block = element(heading ? "h3" : "p");
        inline(block, heading ? heading[1] : line);
        body.append(block);
      }
    }
  }
  return body;
}

export function noteCard(time, title, body) {
  const note = element("details", null, "note");
  const summary = element("summary");
  summary.append(element("time", time), element("strong", title));
  note.append(summary, body);
  return note;
}

export function formatTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString("zh-CN", {
    month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false,
  });
}
