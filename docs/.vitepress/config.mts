import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { defineConfig, type DefaultTheme } from "vitepress";

const sourceRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repositoryRoot = path.resolve(sourceRoot, "../../..");
const repository = "https://github.com/agentscope-ai/ReMe";
const base = process.env.DOCS_BASE || "/";
// A manual Pages deployment can precede the merge to main. Its temporary branch is removed afterwards.
const sourceRef = process.env.GITHUB_REF === "refs/heads/gh-pages" && process.env.GITHUB_SHA || "main";
const sourceBase = `${repository}/blob/${sourceRef}/`;

function pinSourceLinks(text: string) {
  return text.replaceAll(`${repository}/blob/main/`, sourceBase)
    .replaceAll(`${repository}/tree/main/`, `${repository}/tree/${sourceRef}/`);
}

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

function guideRoute(relativePath: string) {
  return relativePath.replace(/(^|\/)index\.md$/, "$1").replace(/\.md$/, "");
}

function buildLlmsFiles(outDir: string) {
  const guides = pages.filter((page) => !/^(en|zh)\/(index|traffic)\.md$/.test(page));
  const index = [
    "# ReMe Documentation",
    "",
    "> A local-first memory file system and a unified context layer for AI agents.",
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
    const source = pinSourceLinks(fs.readFileSync(path.join(sourceRoot, relativePath), "utf8"));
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

type Language = "zh" | "en";

function agentCatalog(lang: string) {
  return JSON.parse(fs.readFileSync(path.join(sourceRoot, ".vitepress", `agents-${lang}.json`), "utf8"));
}

// Build the tabs and their local sidebars from the same route groups.
function navigation(lang: Language) {
  const label = (zh: string, en: string) => lang === "zh" ? zh : en;
  const root = `/${lang}/`;
  const page = (path: string, zh: string, en: string) => ({ text: label(zh, en), link: root + path });
  // An explicit false enables VitePress folding and starts the group open.
  const group = <T extends DefaultTheme.SidebarItem>(zh: string, en: string, items: T[]) =>
    ({ text: label(zh, en), collapsed: false, items });
  const sections = [
    { text: label("入门", "Get started"), groups: [
      group("开始使用", "First steps", [
        page("introduction", "认识 ReMe", "What is ReMe?"),
        page("quick_start", "快速开始", "Quick start"),
      ]),
      group("原理与配置", "Design and setup", [
        page("architecture", "设计与架构", "Architecture"),
        page("configuration", "配置与授权", "Configuration and access"),
      ]),
      group("开源项目", "Open source", [
        page("overview", "项目介绍", "Project overview"),
        page("performance", "Shell 性能评测", "Shell benchmarks"),
        page("contributing", "开源贡献", "Contributing"),
      ]),
    ] },
    { text: label("核心能力", "Core features"), groups: [
      group("ReMe 文件系统", "ReMe File System", [
        page("file_system", "工作区与存储", "Workspace and storage"),
        page("shell", "Shell", "Shell"),
        page("python", "Python CodeAct", "Python CodeAct"),
        page("memory_search", "索引与检索", "Indexes and search"),
        page("indexes/full_text", "全文索引", "Full-text index"),
        page("indexes/tags", "标签索引", "Tag index"),
        page("indexes/links", "链接图索引", "Link graph index"),
      ]),
      group("统一上下文层", "Unified Context Layer", [
        page("context", "跨会话上下文", "Shared context"),
        page("connector", "会话采集", "Session capture"),
        page("context_agent", "Context Agent", "Context Agents"),
        page("memory", "记忆范围", "Memory scopes"),
        page("reminder", "主动提醒", "Reminders"),
      ]),
    ] },
    { text: label("集成", "Integrations"), groups: [
      group("接入 Agent", "Connect an agent", [
        page("integration", "Skill、CLI 与 MCP", "Skill, CLI and MCP"),
      ]),
      group("插件开发", "Plugin development", [
        page("plugins/", "开发指南", "Developer guide"),
        page("plugins/harness_connector", "接入新 Harness", "Harness Connector"),
        page("plugins/domain_context_agent", "领域 Context Agent", "Domain Context Agent"),
      ]),
      group("示例插件", "Example plugins", [
        page("plugins/auto-finance", "Auto Finance", "Auto Finance"),
      ]),
    ] },
    { text: label("参考", "Reference"), groups: [
      group("接口", "API", [
        page("reference/jobs", "Job API", "Job API"),
      ]),
      group("服务运维", "Operations", [
        page("deployment", "部署与恢复", "Deployment and recovery"),
        page("troubleshooting", "问题排查", "Troubleshooting"),
      ]),
    ] },
  ];
  const nav: DefaultTheme.NavItem[] = [
    { text: label("首页", "Home"), link: root, activeMatch: `^${root}$` },
  ];
  const sidebar: DefaultTheme.SidebarMulti = {};
  for (const { text, groups } of sections) {
    const routes = groups.flatMap(({ items }) => items.map(({ link }) => link));
    nav.push({ text, link: routes[0], activeMatch: `^(?:${routes.join("|")})$` });
    for (const route of routes) sidebar[route] = groups;
  }
  const catalog = agentCatalog(lang);
  for (const route of ["prompts", "reference/skills"]) {
    const links = (kind: string, names: string[]) => names.map(name => ({
      text: name,
      link: root + route + `#${kind}/${name}` + (kind === "agent" ? "/query" : ""),
    }));
    sidebar[root + route] = [
      group("智能体", "Agents", links("agent", Object.keys(catalog.agents))),
      group("技能", "Skills", links("skill", Object.keys(catalog.skills))),
      group("工具", "Tools",
        catalog.toolGroups.map(({ text, names, expanded }: { text: string; names: string[]; expanded?: boolean }) => ({
          text: `${text}<span class="tool-count">${names.length}</span>`,
          collapsed: !expanded,
          items: links("tool", names),
        })),
      ),
    ];
  }
  nav.push({ text: label("提示词", "Prompts"), link: root + "prompts", activeMatch: `^${root}(prompts|reference/skills)$` });
  nav.push({ text: label("博客", "Blog"), link: root + "blog/", activeMatch: `^${root}blog/` });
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
      if (target.startsWith(repository + "/")) {
        token.attrs[attributeIndex][1] = pinSourceLinks(target);
      } else if (target && !/^(?:[a-z]+:|#|\/)/i.test(target)) {
        const cleanTarget = target.split("#")[0].split("?")[0];
        const generatedTarget = path.resolve(sourceRoot, path.dirname(env.relativePath), cleanTarget);
        const originalPage = sourcePathFor(env.relativePath);
        const originalTarget = path.posix.join(path.posix.dirname(originalPage), cleanTarget);
        // On case-insensitive disks CONTRIBUTING.md also matches the local contributing.md.
        const mirror = mirroredPaths[originalTarget];
        if (mirror || !fs.existsSync(generatedTarget)) {
          const suffix = target.slice(cleanTarget.length);
          const mirroredPath = mirror || (originalTarget.startsWith("docs/") ? originalTarget.slice("docs/".length) : undefined);

          let url: string;
          if (mirroredPath && fs.existsSync(path.join(sourceRoot, mirroredPath))) {
            url = `/${mirroredPath.replace(/\.md$/, "")}${suffix}`;
          } else {
            url = sourceBase + originalTarget + suffix;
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
  description: "A local-first memory file system and a unified context layer for AI agents",
  base,
  outDir: "../../dist",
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
  transformPageData(pageData, { siteConfig }) {
    pageData.lastUpdated = sourceLastUpdated(pageData.relativePath);
    if (pageData.frontmatter.layout === "AgentExplorer") {
      const lang = pageData.relativePath.split("/")[0];
      pageData.frontmatter.catalog = agentCatalog(lang);
      return;
    }
    if (pageData.frontmatter.layout === "page") return;
    pageData.frontmatter._sourceUrl = sourceBase + sourcePathFor(pageData.relativePath);
    pageData.frontmatter._rawMarkdown = pinSourceLinks(fs.readFileSync(path.join(siteConfig.srcDir, pageData.relativePath), "utf8"));
  },
  buildEnd(siteConfig) {
    buildLlmsFiles(siteConfig.outDir);
  },
  themeConfig: {
    logo: "/reme-icon.svg",
    darkModeSwitchLabel: "Appearance",
    siteTitle: "ReMe",
    nav: navigation("zh").nav,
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
        ...navigation("zh"),
        footer: { message: "基于 Apache 2.0 许可证发布", copyright: "版权所有 © ReMe 贡献者" },
        outline: { label: "页面导航", level: [2, 3] },
        docFooter: { prev: "上一页", next: "下一页" },
        darkModeSwitchLabel: "外观",
        sidebarMenuLabel: "菜单",
        returnToTopLabel: "返回顶部",
      },
    },
    en: {
      label: "English",
      lang: "en-US",
      link: "/en/",
      themeConfig: {
        ...navigation("en"),
        outline: { label: "On this page", level: [2, 3] },
        docFooter: { prev: "Previous page", next: "Next page" },
      },
    },
  },
});
