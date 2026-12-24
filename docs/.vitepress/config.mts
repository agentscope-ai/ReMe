import { mapMarkdownTargets } from "./markdown-links.mjs";
import { sections as tabs, tabRoute, publicPath } from "./routes.mjs";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { defineConfig, type DefaultTheme } from "vitepress";
import { defaultLanguage, languages, messages } from "./i18n/index.mjs";

const sourceRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repositoryRoot = path.resolve(sourceRoot, "../../..");
const repository = "https://github.com/agentscope-ai/ReMe";
const base = process.env.DOCS_BASE || "/";
// A manual Pages deployment can precede the merge to main. Its temporary branch is removed afterwards.
const sourceRef = process.env.GITHUB_REF === "refs/heads/gh-pages" && process.env.GITHUB_SHA || "main";
const sourceBase = `${repository}/blob/${sourceRef}/`;

const siteOrigin = "https://reme.agentscope.io";

const sourceMap: Record<string, string> = JSON.parse(fs.readFileSync(path.join(sourceRoot, ".source-map.json"), "utf8"));
const mirroredPaths = Object.fromEntries(
  Object.entries(sourceMap)
    .filter(([destination, source]) => source.endsWith(".md") && destination.endsWith(".md"))
    .map(([destination, source]) => [source, destination]),
);

function collectMarkdown(directory: string, root = directory): string[] {
  const files: string[] = [];
  for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
    if (entry.name.startsWith(".") || entry.name === "public" || entry.name === "figure") continue;
    const absolute = path.join(directory, entry.name);
    if (entry.isDirectory()) files.push(...collectMarkdown(absolute, root));
    else if (entry.name.endsWith(".md")) files.push(path.relative(root, absolute).replaceAll(path.sep, "/"));
  }
  return files.sort();
}

const pages = collectMarkdown(sourceRoot).filter((page) => page !== "index.md");

const rewrites = Object.fromEntries(pages.filter(file => publicPath(file) !== file).map(file => [file, publicPath(file)]));
const sources = new Map(pages.map(file => [publicPath(file), file]));

function pageRoute(file: string) {
  return file.replace(/(^|\/)index\.md$/, "$1").replace(/\.md$/, "");
}

function guideRoute(relativePath: string) {
  return pageRoute(publicPath(relativePath));
}

// Serve section bookmarks and legacy links identically in development and on Pages.
const redirects = new Map(Object.keys(rewrites).map(file => [pageRoute(file), guideRoute(file)]));
for (const lang of languages) {
  redirects.set(`${lang}/start/`, `${lang}/${tabRoute(tabs.start.first[0])}`);
}

// The site, clipboard and text exports share one mapping from source files to public URLs.
function resolveLink(file: string, href: string, portable = false): string {
  const target = href.startsWith(siteOrigin + "/") ? href.slice(siteOrigin.length) : href;
  const site = portable ? siteOrigin : "";
  if (target.startsWith(repository + "/")) {
    return target.replace(repository + "/blob/main/", sourceBase)
      .replace(repository + "/tree/main/", repository + "/tree/" + sourceRef + "/")
      .replace(repository + "/archive/main.zip", repository + "/archive/" + sourceRef + ".zip");
  }
  if (/^(?:[a-z][\w+.-]*:|\/\/)/i.test(target)) return target;
  if (target.startsWith("#")) return portable ? site + "/" + guideRoute(file) + target : target;
  if (target.startsWith("/")) {
    return site + target.replace(/^\/([^/]+)\/([^?#]+)/, (_, lang, slug) => "/" + lang + "/" + tabRoute(slug));
  }
  const clean = target.split(/[?#]/)[0];
  const suffix = target.slice(clean.length);
  const doc = path.posix.join(path.posix.dirname(file), clean);
  // Job descriptions are generated from YAML, but the guide links are relative to docs/.
  const original = sourcePathFor(file);
  const origin = original.endsWith(".md") ? original : "docs/" + file;
  const source = path.posix.join(path.posix.dirname(origin), clean);
  const mirror = mirroredPaths[source];
  const guide = mirror || (pages.includes(doc) ? doc : source.replace(/^docs\//, ""));
  if (pages.includes(guide)) return site + "/" + guideRoute(guide) + suffix;
  if (doc.startsWith("figure/")) {
    return portable ? `https://raw.githubusercontent.com/agentscope-ai/ReMe/${sourceRef}/docs/${doc}${suffix}` : target;
  }
  return sourceBase + source + suffix;
}

function portableMarkdown(file: string) {
  const markdown = fs.readFileSync(path.join(sourceRoot, file), "utf8");
  return mapMarkdownTargets(markdown, (href: string) => resolveLink(file, href, true));
}

function buildLlmsFiles(outDir: string) {
  const standalone = new Set(languages.flatMap(lang => [`${lang}/index.md`, `${lang}/traffic.md`]));
  const guides = pages.filter(page => !standalone.has(page));
  const index = [
    "# ReMe Documentation",
    "",
    "> ReMe gives AI agents a shared context layer built on local-first memory.",
    "",
    ...guides.map((relativePath) => {
      const source = fs.readFileSync(path.join(sourceRoot, relativePath), "utf8");
      const title = source.match(/^title:\s*(.+)$/m)?.[1]
        || source.match(/^#\s+(.+)$/m)?.[1]
        || path.basename(relativePath, ".md");
      const route = guideRoute(relativePath);
      return `- [${title}](https://reme.agentscope.io/${route})`;
    }),
    "",
  ];
  fs.writeFileSync(path.join(outDir, "llms.txt"), index.join("\n"), "utf8");

  const full = ["# ReMe Documentation", ""];
  for (const relativePath of guides) {
    const source = portableMarkdown(relativePath);
    full.push(`<!-- source: ${sourcePathFor(relativePath)} -->`, "", source, "", "---", "");
    const pageDir = path.join(outDir, guideRoute(relativePath));
    fs.mkdirSync(pageDir, { recursive: true });
    fs.writeFileSync(path.join(pageDir, "llms.txt"), source, "utf8");
  }
  fs.writeFileSync(path.join(outDir, "llms-full.txt"), full.join("\n"), "utf8");
}

function sourcePathFor(relativePath: string) {
  return sourceMap[relativePath] || `docs/${relativePath}`;
}

const hasGitHistory = fs.existsSync(path.join(repositoryRoot, ".git"));

function sourceLastUpdated(relativePath: string): number | undefined {
  const sourcePath = sourcePathFor(relativePath);
  if (hasGitHistory) {
    try {
      const timestamp = execFileSync("git", ["log", "-1", "--format=%ct", "--", sourcePath], {
        cwd: repositoryRoot,
        encoding: "utf8",
      }).trim();
      if (timestamp) return Number(timestamp) * 1000;
    } catch {
      // Git may be unavailable even when checkout metadata is present.
    }
  }
  try {
    return fs.statSync(path.join(repositoryRoot, sourcePath)).mtimeMs;
  } catch {
    return undefined;
  }
}

type Messages = (typeof messages)[keyof typeof messages];

function agentCatalog(lang: string) {
  return JSON.parse(fs.readFileSync(path.join(sourceRoot, ".vitepress", `agents-${lang}.json`), "utf8"));
}

// Build the tabs and their local sidebars from the same route groups.
function navigation(lang: string, { nav: labels, groups, pages }: Messages) {
  const root = `/${lang}/`;
  const page = (path: keyof Messages["pages"]) => ({ text: pages[path], link: root + tabRoute(path) });
  // An explicit false enables VitePress folding and starts the group open.
  const group = <T extends DefaultTheme.SidebarItem>(key: keyof Messages["groups"], items: T[]) =>
    ({ text: groups[key], collapsed: false, items });
  const sections = Object.entries(tabs).map(([tab, groups]) => ({
    tab, text: labels[tab as keyof Messages["nav"]],
    groups: Object.entries(groups).map(([key, slugs]) =>
      group(key as keyof Messages["groups"], slugs.map(slug => page(slug as keyof Messages["pages"])))),
  }));
  const nav: DefaultTheme.NavItem[] = [];
  const sidebar: DefaultTheme.SidebarMulti = {};
  function addSection({ text, groups }: (typeof sections)[number]) {
    const routes = groups.flatMap(({ items }) => items.map(({ link }) => link));
    nav.push({ text, link: routes[0], activeMatch: `^(?:${routes.join("|")})$` });
    // VitePress prefix-matches the source path. Keep memory.md distinct from memory_search.md.
    for (const route of routes) sidebar[route + (route.endsWith("/") ? "index.md" : ".md")] = groups;
  }

  const catalog = agentCatalog(lang);
  for (const route of ["prompts", "prompts/skills"]) {
    const links = (kind: string, names: string[]) => names.map(name => ({
      text: name,
      link: root + route + `#${kind}/${name}` + (kind === "agent" ? "/query" : ""),
    }));
    sidebar[root + route + ".md"] = [
      group("agents", links("agent", Object.keys(catalog.agents))),
      group("skills", links("skill", Object.keys(catalog.skills))),
      group("tools",
        catalog.toolGroups.map(({ text, names, expanded }: { text: string; names: string[]; expanded?: boolean }) => ({
          text: `${text}<span class="tool-count">${names.length}</span>`,
          collapsed: !expanded,
          items: links("tool", names),
        })),
      ),
    ];
  }
  for (const section of sections) {
    if (section.tab === "research") {
      nav.push({ text: labels.prompts, link: root + "prompts", activeMatch: `^${root}prompts(?:/skills)?$` });
    }
    addSection(section);
  }
  nav.push({ text: labels.blog, link: root + "blog/", activeMatch: `^${root}blog/` });
  return { nav, sidebar };
}

function configureRepositoryLinks(md: any) {
  for (const ruleName of ["link_open", "image"] as const) {
    const original = md.renderer.rules[ruleName];
    md.renderer.rules[ruleName] = (tokens: any[], index: number, options: any, env: any, self: any) => {
      const attribute = ruleName === "image" ? "src" : "href";
      const token = tokens[index];
      const attributeIndex = token.attrIndex(attribute);
      const target = attributeIndex >= 0 ? token.attrs[attributeIndex][1] : "";
      if (ruleName === "image" && /\/figure\/reme(?:5\/|-)/.test(target)) {
        token.attrSet("data-diagram", "");
      }
      if (target) {
        const file = sources.get(env.relativePath) ?? env.relativePath;
        token.attrSet(attribute, resolveLink(file, target));
      }
      return original ? original(tokens, index, options, env, self) : self.renderToken(tokens, index, options);
    };
  }
}

const locales = Object.fromEntries(Object.entries(messages).map(([lang, text]) => {
  const { locale, theme } = text;
  return [lang, {
    label: locale.name, lang: locale.lang, link: `/${lang}/`,
    description: text.home.subtitle,
    themeConfig: {
      ...navigation(lang, text),
      ...theme,
      outline: { ...theme.outline, level: [2, 3] },
    } satisfies DefaultTheme.Config,
  }];
}));

const searchLocales = Object.fromEntries(Object.entries(messages).map(([lang, { search }]) => [
  lang, { translations: {
    button: { buttonText: search.button, buttonAriaLabel: search.button },
    modal: search.modal,
  } },
]));

export default defineConfig({
  lang: messages[defaultLanguage].locale.lang,
  title: "ReMe",
  description: locales[defaultLanguage].description,
  base,
  outDir: "../../dist",
  cleanUrls: true,
  rewrites,
  vite: {
    plugins: [{
      name: "reme-legacy-docs",
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          // Browsers can request the fallback icon before the dev client mounts the page head.
          if (req.url === "/favicon.ico") req.url = base + "reme-icon.svg";
          if (!req.url?.startsWith(base) || (req.method !== "GET" && req.method !== "HEAD")) return next();
          const url = new URL(req.url, "http://localhost");
          const slug = url.pathname.slice(base.length).replace(/\/index\.html$/, "/").replace(/\.html$/, "");
          const target = redirects.get(slug) ?? redirects.get(slug + "/");
          if (!target) return next();
          res.writeHead(302, { Location: base + target + url.search });
          res.end();
        });
      },
    }],
  },
  lastUpdated: false,
  ignoreDeadLinks: [/^http:\/\/localhost(?::\d+)?(?:\/|$)/],
  sitemap: {
    hostname: "https://reme.agentscope.io",
    transformItems(items) {
      function pageFor(url: string) {
        const route = url.replace(/^\/+/, "");
        return !route || route.endsWith("/") ? `${route}index.md` : `${route}.md`;
      }
      return items.filter((item) => sources.has(pageFor(item.url))).map((item) => {
        const links = item.links?.filter((link) => sources.has(pageFor(link.url)));
        return { ...item, links, lastmod: sourceLastUpdated(sources.get(pageFor(item.url))!) };
      });
    },
  },
  head: [
    ["link", { rel: "icon", type: "image/svg+xml", href: `${base}reme-icon.svg` }],
    ["meta", { name: "theme-color", content: "#ffffff", media: "(prefers-color-scheme: light)" }],
    ["meta", { name: "theme-color", content: "#101115", media: "(prefers-color-scheme: dark)" }],
    ["script", {
      defer: "",
      src: "https://cloud.umami.is/script.js",
      "data-website-id": "8cafe9df-d883-4046-b5e9-36dfd21a4884",
      "data-domains": "reme.agentscope.io",
    }],
  ],
  markdown: {
    config: configureRepositoryLinks,
  },
  transformPageData(pageData) {
    if (pageData.filePath === "index.md") {
      const home = `${base}${defaultLanguage}/`;
      pageData.frontmatter.head = [
        ["meta", { "http-equiv": "refresh", content: `0; url=${home}` }],
        ["link", { rel: "canonical", href: "https://reme.agentscope.io" + home }],
      ];
      return;
    }
    if (pageData.frontmatter.layout === "AgentExplorer") {
      const lang = pageData.filePath.split("/")[0];
      pageData.frontmatter.catalog = agentCatalog(lang);
      return;
    }
    if (pageData.frontmatter.layout === "page") return;
    pageData.frontmatter._sourceUrl = sourceBase + sourcePathFor(pageData.filePath);
    pageData.frontmatter._rawMarkdown = portableMarkdown(pageData.filePath);
  },
  buildEnd(siteConfig) {
    buildLlmsFiles(siteConfig.outDir);
    // GitHub Pages has no server-side redirect rules. Preserve query strings and anchors.
    for (const [route, destination] of redirects) {
      const target = base + destination;
      const dir = path.join(siteConfig.outDir, route);
      const alias = route.endsWith("/") ? path.join(dir, "index.html") : dir + ".html";
      fs.mkdirSync(dir, { recursive: true });
      fs.copyFileSync(path.join(siteConfig.outDir, destination, "llms.txt"), path.join(dir, "llms.txt"));
      fs.writeFileSync(alias, `<!doctype html><meta charset="utf-8"><meta name="robots" content="noindex">
<link rel="canonical" href="https://reme.agentscope.io${target}">
<script>location.replace(${JSON.stringify(target)} + location.search + location.hash)</script>
<meta http-equiv="refresh" content="0; url=${target}"><a href="${target}">ReMe</a>`);
    }
  },
  themeConfig: {
    logo: "/reme-icon.svg",
    siteTitle: "ReMe",
    nav: locales[defaultLanguage].themeConfig.nav,
    search: { provider: "local", options: { locales: searchLocales } },
    socialLinks: [{ icon: "github", link: repository }],
  },
  locales,
});
