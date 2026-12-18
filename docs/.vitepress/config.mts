import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { defineConfig, type DefaultTheme } from "vitepress";
import { legacyRoutes } from "./legacy-routes.mjs";

const sourceRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repositoryRoot = path.resolve(sourceRoot, "../../..");
const repository = "https://github.com/agentscope-ai/ReMe";
const base = process.env.DOCS_BASE || "/";

function readSourceMap(): Record<string, string> {
  try {
    return JSON.parse(fs.readFileSync(path.join(sourceRoot, ".source-map.json"), "utf8"));
  } catch {
    return {};
  }
}

const sourceMap = readSourceMap();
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

// Old addresses stay reachable, but only canonical documents belong in the indexes.
const pages = collectMarkdown(sourceRoot).filter((page) => {
  if (page === "index.md") return false;
  const source = fs.readFileSync(path.join(sourceRoot, page), "utf8");
  return !source.includes("name: robots, content: noindex");
});

function buildLlmsFiles(outDir: string) {
  const index = [
    "# ReMe Documentation",
    "",
    "> Local-first, file-native memory for agents.",
    "",
    ...pages.map((relativePath) => {
      const source = fs.readFileSync(path.join(sourceRoot, relativePath), "utf8");
      const title = source.match(/^#\s+(.+)$/m)?.[1]
        || source.match(/^title:\s*(.+)$/m)?.[1]
        || path.basename(relativePath, ".md");
      const route = relativePath.replace(/(^|\/)index\.md$/, "$1").replace(/\.md$/, "");
      return `- [${title}](https://reme.agentscope.io/${route})`;
    }),
    "",
  ];
  fs.writeFileSync(path.join(outDir, "llms.txt"), index.join("\n"), "utf8");

  const full = ["# ReMe Documentation", ""];
  for (const relativePath of pages) {
    const source = fs.readFileSync(path.join(sourceRoot, relativePath), "utf8");
    full.push(`<!-- source: ${sourcePathFor(relativePath)} -->`, "", source, "", "---", "");
    const pageDir = path.join(outDir, relativePath.replace(/\.md$/, ""));
    fs.mkdirSync(pageDir, { recursive: true });
    fs.writeFileSync(path.join(pageDir, "llms.txt"), source, "utf8");
  }
  fs.writeFileSync(path.join(outDir, "llms-full.txt"), full.join("\n"), "utf8");
}

function sourcePathFor(relativePath: string) {
  return sourceMap[relativePath] || `docs/${relativePath}`;
}

function sourceLastUpdated(relativePath: string): number | undefined {
  const sourcePath = sourcePathFor(relativePath);
  try {
    const timestamp = execFileSync("git", ["log", "-1", "--format=%ct", "--", sourcePath], {
      cwd: repositoryRoot,
      encoding: "utf8",
    }).trim();
    if (timestamp) return Number(timestamp) * 1000;
  } catch {
    // Fall back to the canonical file timestamp outside a Git checkout.
  }
  try {
    return fs.statSync(path.join(repositoryRoot, sourcePath)).mtimeMs;
  } catch {
    return undefined;
  }
}

const legacyRedirectScript = `(() => {
  const routes = ${JSON.stringify(legacyRoutes)};
  const id = new URLSearchParams(window.location.search).get("doc");
  const target = id && routes[id];
  const base = ${JSON.stringify(base)};
  if (target) {
    const destination = /^https?:/.test(target)
      ? target
      : base.replace(/\\/$/, "") + target;
    window.location.replace(destination + window.location.hash);
    return;
  }
  const root = base.endsWith("/") ? base : base + "/";
  if (window.location.pathname === root) {
    window.location.replace(root + "zh/" + window.location.hash);
  }
})();`;

type Language = "zh" | "en";

function nav(lang: Language) {
  const zh = lang === "zh";
  return [
    { text: zh ? "快速开始" : "Quick start", link: `/${lang}/quick_start` },
    { text: "File System", link: `/${lang}/file_system` },
    { text: "Context Agent", link: `/${lang}/context_agent` },
    { text: zh ? "插件" : "Plugins", link: `/${lang}/plugins/` },
    { text: zh ? "参考" : "Reference", link: `/${lang}/reference/jobs` },
    { text: zh ? "博客" : "Blog", link: `/${lang}/blog/`, activeMatch: `^/${lang}/blog/` },
  ];
}

function sidebars(lang: Language): DefaultTheme.Sidebar {
  const zh = lang === "zh";
  const link = (path: string, cn: string, en: string) => ({ text: zh ? cn : en, link: `/${lang}/${path}` });
  return [
    { text: "ReMe", items: [
      link("introduction", "项目介绍", "Introduction"),
      link("quick_start", "快速开始", "Quick start"),
      link("configuration", "选择配置", "Configuration"),
    ] },
    { text: "File System", items: [
      link("file_system", "工作区与存储", "Workspace and storage"),
      link("shell", "Shell", "Shell"),
      link("python", "Python CodeAct", "Python CodeAct"),
      link("memory_search", "索引与检索", "Indexes and search"),
      link("integration", "Agent 接入", "Connect an agent"),
    ] },
    { text: "Context Agent", items: [
      link("connector", "会话采集", "Connectors"),
      link("context_agent", "任务与处理流程", "Tasks and processing"),
      link("memory", "长期记忆", "Long-term memory"),
      link("context", "跨会话上下文", "Shared context"),
      link("reminder", "主动提醒", "Reminders"),
    ] },
    { text: zh ? "插件" : "Plugins", items: [
      link("plugins/", "贡献路径", "Contribution paths"),
      link("plugins/harness_connector", "接入新 Harness", "Harness Connector"),
      link("plugins/domain_context_agent", "领域 Context Agent", "Domain Context Agent"),
      link("plugins/finance-watch", "Finance Watch", "Finance Watch"),
      link("contributing", "开源贡献", "Contributing"),
    ] },
    { text: zh ? "参考" : "Reference", items: [
      link("deployment", "部署与恢复", "Deployment and recovery"),
      link("reference/jobs", "Job API", "Job API"),
      link("reference/skills", "内置 Skills", "Built-in Skills"),
    ] },
  ];
}

function configureRepositoryLinks(md: any) {
  for (const ruleName of ["link_open", "image"] as const) {
    const original = md.renderer.rules[ruleName];
    md.renderer.rules[ruleName] = (tokens: any[], index: number, options: any, env: any, self: any) => {
      const attribute = ruleName === "image" ? "src" : "href";
      const token = tokens[index];
      const attributeIndex = token.attrIndex(attribute);
      const target = attributeIndex >= 0 ? token.attrs[attributeIndex][1] : "";
      if (target && !/^(?:[a-z]+:|#|\/)/i.test(target)) {
        const cleanTarget = target.split("#")[0].split("?")[0];
        const generatedTarget = path.resolve(sourceRoot, path.dirname(env.relativePath), cleanTarget);
        if (!fs.existsSync(generatedTarget)) {
          const originalPage = sourcePathFor(env.relativePath);
          const originalTarget = path.posix.normalize(path.posix.join(path.posix.dirname(originalPage), cleanTarget));
          const suffix = target.slice(cleanTarget.length);
          const mirroredPath = mirroredPaths[originalTarget]
            || (originalTarget.startsWith("docs/") ? originalTarget.slice("docs/".length) : undefined);

          let url: string;
          if (mirroredPath && fs.existsSync(path.join(sourceRoot, mirroredPath))) {
            url = `/${mirroredPath.replace(/\.md$/, "")}${suffix}`;
          } else {
            url = `${repository}/blob/main/${originalTarget}${suffix}`;
          }
          token.attrs[attributeIndex][1] = url;
        }
      }
      return original ? original(tokens, index, options, env, self) : self.renderToken(tokens, index, options);
    };
  }
}

export default defineConfig({
  lang: "zh-CN",
  title: "ReMe",
  description: "Local-first, file-native memory for agents",
  base,
  cleanUrls: true,
  lastUpdated: true,
  ignoreDeadLinks: [/^http:\/\/localhost(?::\d+)?(?:\/|$)/],
  sitemap: {
    hostname: "https://reme.agentscope.io",
    transformItems(items) {
      function pageFor(url: string) {
        const route = url.replace(/^\/+/, "");
        return !route || route.endsWith("/") ? `${route}index.md` : `${route}.md`;
      }
      return items.filter((item) => pages.includes(pageFor(item.url))).map((item) => {
        const links = item.links?.filter((link) => pages.includes(pageFor(link.url)));
        return { ...item, links, lastmod: sourceLastUpdated(pageFor(item.url)) };
      });
    },
  },
  head: [
    ["link", { rel: "icon", type: "image/svg+xml", href: `${base}reme-icon.svg` }],
    ["meta", { name: "theme-color", content: "#087f6a", media: "(prefers-color-scheme: light)" }],
    ["meta", { name: "theme-color", content: "#0d1512", media: "(prefers-color-scheme: dark)" }],
    ["script", {
      defer: "",
      src: "https://cloud.umami.is/script.js",
      "data-website-id": "8cafe9df-d883-4046-b5e9-36dfd21a4884",
      "data-domains": "reme.agentscope.io",
    }],
    ["script", {}, legacyRedirectScript],
  ],
  markdown: {
    config: configureRepositoryLinks,
  },
  transformPageData(pageData, { siteConfig }) {
    const sourcePath = path.join(siteConfig.srcDir, pageData.relativePath);
    const source = sourcePathFor(pageData.relativePath);
    pageData.frontmatter._sourcePath = pageData.frontmatter.redirect || source.startsWith("benchmark/") ? "" : source;
    pageData.lastUpdated = sourceLastUpdated(pageData.relativePath);
    try {
      pageData.frontmatter._rawMarkdown = fs.readFileSync(sourcePath, "utf8");
    } catch {
      pageData.frontmatter._rawMarkdown = "";
    }
  },
  buildEnd(siteConfig) {
    buildLlmsFiles(siteConfig.outDir);
  },
  themeConfig: {
    logo: "/reme-icon.svg",
    siteTitle: "ReMe",
    nav: [
      ...nav("zh"),
      {
        text: "语言",
        items: [
          { text: "简体中文", link: "/zh/" },
          { text: "English", link: "/en/" },
        ],
      },
    ],
    outline: { label: "页面导航", level: [2, 3] },
    search: {
      provider: "local",
      options: {
        locales: {
          zh: {
            translations: {
              button: { buttonText: "搜索文档", buttonAriaLabel: "搜索文档" },
              modal: {
                noResultsText: "没有找到相关内容",
                resetButtonTitle: "清除查询",
                footer: { selectText: "选择", navigateText: "切换", closeText: "关闭" },
              },
            },
          },
        },
      },
    },
    socialLinks: [{ icon: "github", link: repository }],
    footer: {
      message: "Released under the Apache-2.0 License.",
      copyright: "Copyright ReMe contributors",
    },
  },
  locales: {
    zh: {
      label: "简体中文",
      lang: "zh-CN",
      link: "/zh/",
      themeConfig: {
        nav: nav("zh"),
        sidebar: sidebars("zh"),
        outline: { label: "页面导航", level: [2, 3] },
        docFooter: { prev: "上一页", next: "下一页" },
        darkModeSwitchLabel: "外观",
        sidebarMenuLabel: "菜单",
        returnToTopLabel: "返回顶部",
        langMenuLabel: "切换语言",
      },
    },
    en: {
      label: "English",
      lang: "en-US",
      link: "/en/",
      themeConfig: {
        nav: nav("en"),
        sidebar: sidebars("en"),
        outline: { label: "On this page", level: [2, 3] },
        docFooter: { prev: "Previous page", next: "Next page" },
      },
    },
  },
});
