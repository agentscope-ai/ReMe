import { parse } from "parse5";

function readPage(html) {
  const ids = new Set();
  const links = [];
  const visit = (node) => {
    const attributes = new Map((node.attrs || []).map(({ name, value }) => [name, value]));
    if (attributes.has("id")) ids.add(attributes.get("id"));
    if (node.tagName === "a") {
      if (attributes.has("name")) ids.add(attributes.get("name"));
      if (attributes.has("href")) links.push(attributes.get("href"));
    }
    for (const child of node.childNodes || []) visit(child);
  };
  visit(parse(html));
  return { ids, links };
}

function pageUrl(relativePath) {
  if (relativePath === "index.html") return "/";
  if (relativePath.endsWith("/index.html")) return `/${relativePath.slice(0, -"index.html".length)}`;
  return `/${relativePath.slice(0, -".html".length)}`;
}

function resolveRoute(pathname, files) {
  const relativePath = decodeURIComponent(pathname).replace(/^\/+/, "");
  if (!relativePath) return files.has("index.html") ? "index.html" : undefined;
  const candidates = relativePath.endsWith("/")
    ? [`${relativePath}index.html`]
    : [relativePath, `${relativePath}.html`, `${relativePath}/index.html`];
  return candidates.find((candidate) => files.has(candidate));
}

/** Check static HTML routes and fragments without contacting external sites. */
export function findBrokenLinks(htmlPages, files = new Set(htmlPages.keys())) {
  const pages = new Map([...htmlPages].map(([name, html]) => [name, readPage(html)]));
  const broken = [];
  for (const [source, page] of pages) {
    const currentUrl = new URL(pageUrl(source), "https://reme-docs.local");
    for (const href of page.links) {
      let target;
      let targetFile;
      let fragment;
      try {
        target = new URL(href, currentUrl);
        if (target.origin !== currentUrl.origin) continue;
        targetFile = resolveRoute(target.pathname, files);
        // Text-fragment directives do not name an element, but an anchor before
        // the directive still must resolve to an element on the destination page.
        fragment = decodeURIComponent(target.hash.slice(1).split(":~:")[0]);
      } catch {
        broken.push(`${source}: ${href} (invalid URL or encoding)`);
        continue;
      }
      if (!targetFile) broken.push(`${source}: ${href} (missing target)`);
      else if (fragment && pages.has(targetFile) && !pages.get(targetFile).ids.has(fragment)) {
        // HTML defines #top as the start of the document if no matching ID exists.
        if (fragment.toLowerCase() !== "top") broken.push(`${source}: ${href} (missing fragment)`);
      }
    }
  }
  return broken;
}
