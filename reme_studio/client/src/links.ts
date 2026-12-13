/** Resolve a literal file path without interpreting URL escapes or fragments. */
export function resolveWorkspaceFile(
  path: string,
  workspace = "",
): string | undefined {
  return containedPath(path, "", workspace);
}

const wikiPrefix = "#reme-file=";

// Like splitext in the graph, leading dots alone do not start an extension.
function hasExtension(path: string) {
  const name = path.slice(path.lastIndexOf("/") + 1);
  return name.replace(/^\.+/, "").includes(".");
}

/** Only bare document names need the graph's same-folder and unique-name lookup. */
export function shortWikiName(href: string): string | undefined {
  if (!href.startsWith(wikiPrefix)) return;
  try {
    const name = decodeURIComponent(href.slice(wikiPrefix.length));
    if (!/[\\/:]/.test(name) && (!hasExtension(name) || /\.md$/i.test(name)))
      return name;
  } catch {
    return;
  }
}

function decodeUriPath(path: string, absolute: boolean) {
  return path
    .split("/")
    .map((raw) => {
      const value = decodeURIComponent(raw);
      if (
        /[\\/]/.test(value) ||
        (absolute && !value) ||
        ((value === "." || value === "..") && (absolute || value !== raw))
      ) {
        throw new Error("Invalid document path");
      }
      return value;
    })
    .join("/");
}

/** Resolve workspace links without allowing them to escape the configured root. */
export function resolveWorkspaceLink(
  href: string,
  current = "",
  workspace = "",
): string | undefined {
  try {
    const wiki = href.startsWith(wikiPrefix);
    if (href.startsWith("#") && !wiki) return;
    let path = wiki
      ? decodeURIComponent(href.slice(wikiPrefix.length))
      : href.split(/[?#]/)[0];
    const uri = path.startsWith("remefs://");
    const native =
      !wiki && (/^file:/i.test(path) || /^[a-z]:[\\/]/i.test(path));
    if (uri) {
      path = decodeUriPath(path.slice("remefs://".length), true);
    } else if (!wiki && /^file:/i.test(path)) {
      const url = new URL(path);
      if (url.host && url.host !== "localhost") return;
      path = decodeURIComponent(url.pathname);
      if (/^[a-z]:/i.test(workspace) && /^\/[a-z]:\//i.test(path))
        path = path.slice(1);
    } else if (!wiki && !native) {
      path = decodeUriPath(path, false);
    }
    if (!path || /(^|\/)\.{1,2}$/.test(path) || path.endsWith("/")) return;
    if (!native && (path.includes("//") || /[\\\x00-\x1f\x7f]/.test(path)))
      return;
    const relative =
      !uri && (!wiki || !path.includes("/") || /^\.\.?\//.test(path));
    const resolved = containedPath(path, relative ? current : "", workspace);
    const document = wiki || uri || (!native && /\.md$/i.test(current));
    return resolved && document && !hasExtension(resolved)
      ? resolved + ".md"
      : resolved;
  } catch {
    return;
  }
}

function containedPath(path: string, current: string, workspace: string) {
  const root = workspace.replaceAll("\\", "/").replace(/\/$/, "");
  const windows = /^[a-z]:/i.test(root);
  let target = path.replaceAll("\\", "/");
  const absolute = target.startsWith("/") || /^[a-z]:\//i.test(target);
  if (absolute) {
    const compare = (value: string) => (windows ? value.toLowerCase() : value);
    if (!workspace || !compare(target).startsWith(compare(root) + "/")) return;
    target = target.slice(root.length + 1);
  } else if (/^[a-z][a-z\d+.-]*:/i.test(target) || target.startsWith("~"))
    return;
  if (!target || target.includes("\0")) return;
  const parts: string[] = [];
  const relative =
    !absolute && current
      ? current.split("/").slice(0, -1).join("/") + "/" + target
      : target;
  for (const part of relative.split("/")) {
    if (part === "..") {
      if (!parts.length) return;
      parts.pop();
    } else if (part && part !== ".") parts.push(part);
  }
  if (!parts.length) return;
  return parts.join("/");
}
