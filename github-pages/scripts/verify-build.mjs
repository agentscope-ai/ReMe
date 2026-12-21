import assert from "node:assert/strict";
import { access, readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outputDir = path.join(siteDir, "dist");
const sourceRef = process.env.GITHUB_REF === "refs/heads/gh-pages" && process.env.GITHUB_SHA || "main";
const sourcePrefix = `/agentscope-ai/ReMe/blob/${sourceRef}/`;

async function collectFiles(directory, prefix = "") {
  const files = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const relativePath = path.posix.join(prefix, entry.name);
    if (entry.isDirectory()) files.push(...await collectFiles(path.join(directory, entry.name), relativePath));
    else files.push(relativePath);
  }
  return files;
}

function checkSidebar(html, route) {
  const sidebar = html.match(/<nav [^>]*id="VPSidebarNav"[^>]*>(.*?)<\/nav>/s)?.[1] ?? "";
  const groups = [...sidebar.matchAll(/<section class="VPSidebarItem level-0([^"]*)"/g)];
  assert.ok(groups.length >= 2, `missing sidebar groups in ${route}`);
  for (const [, state] of groups) {
    assert.match(state, /\bcollapsible\b/, `fixed sidebar group in ${route}`);
    assert.doesNotMatch(state, /\bcollapsed\b/, `sidebar group starts closed in ${route}`);
  }
  return sidebar;
}

function pageUrl(relativePath) {
  if (relativePath === "index.html") return "/";
  if (relativePath.endsWith("/index.html")) return `/${relativePath.slice(0, -"index.html".length)}`;
  return `/${relativePath.slice(0, -".html".length)}`;
}

function routeExists(pathname, files) {
  const relativePath = decodeURIComponent(pathname).replace(/^\/+/, "");
  if (!relativePath) return files.has("index.html");
  if (relativePath.endsWith("/")) return files.has(`${relativePath}index.html`);
  return files.has(relativePath) || files.has(`${relativePath}.html`) || files.has(`${relativePath}/index.html`);
}

const requiredFiles = [
  "index.html",
  "404.html",
  "CNAME",
  "reme-icon.svg",
  "hashmap.json",
  "sitemap.xml",
  "llms.txt",
  "llms-full.txt",
  ...["zh", "en"].flatMap((lang) => [
    "index", "overview", "performance", "traffic", "introduction", "architecture", "quick_start", "configuration",
    "integration", "file_system", "shell", "python", "memory_search", "context_agent", "connector",
    "context", "memory", "reminder", "plugins/index", "plugins/harness_connector", "plugins/domain_context_agent",
    "plugins/auto-finance", "contributing", "blog/index", "blog/reme5", "reference/skills", "prompts", "reference/jobs",
    "deployment", "troubleshooting",
  ].map((page) => `${lang}/${page}.html`)),
  "zh/configuration/llms.txt",
  "en/configuration/llms.txt",
];

for (const relativePath of requiredFiles) await access(path.join(outputDir, relativePath));

assert.equal((await readFile(path.join(outputDir, "CNAME"), "utf8")).trim(), "reme.agentscope.io");

const homepage = await readFile(path.join(outputDir, "index.html"), "utf8");
assert.ok(homepage.includes('href="/en/"'), "root language switch must link to /en/");
assert.ok(!homepage.includes('href="/en/ex"'), "root language switch must not produce /en/ex");

const sitemap = await readFile(path.join(outputDir, "sitemap.xml"), "utf8");
assert.ok(sitemap.includes("<lastmod>"), "sitemap must include canonical-source update times");
assert.ok(!sitemap.includes("<loc>https://reme.agentscope.io/</loc>"), "root redirect must not be indexed");
assert.ok(!sitemap.includes('hreflang="zh-CN" href="https://reme.agentscope.io/"'), "root must not duplicate zh-CN");

assert.ok(sitemap.includes("/en/file_system<"), "the file system guide must be indexed");

function links(html) {
  return [...html.matchAll(/<a\b[^>]*href="([^"]+)"/g)].map(([, href]) => href);
}

for (const lang of ["zh", "en"]) {
  const home = await readFile(path.join(outputDir, lang, "index.html"), "utf8");
  for (const guide of ["quick_start", "architecture", "file_system", "context_agent", "integration", "reminder", "plugins/"]) {
    assert.ok(home.includes(`href="/${lang}/${guide}"`), `missing home link to ${lang}/${guide}`);
  }
  const overview = await readFile(path.join(outputDir, lang, "overview.html"), "utf8");
  const contributing = await readFile(path.join(outputDir, lang, "contributing.html"), "utf8");
  const other = lang === "zh" ? "en" : "zh";
  const bodyLinks = (html) => links(html.match(/<main\b[^>]*>(.*?)<\/main>/s)?.[1] ?? "");
  assert.ok(bodyLinks(contributing).includes(`/${other}/contributing`), `missing translated guide for ${lang}`);
  assert.ok(bodyLinks(overview).includes(`/${lang}/contributing`), `missing contributing link for ${lang}`);
  const performance = await readFile(path.join(outputDir, lang, "performance.html"), "utf8");
  const anchor = lang === "zh" ? "复现实验" : "reproduce";
  const targets = links(overview).map((link) => decodeURI(link));
  assert.ok(targets.includes(`/${lang}/performance`));
  assert.ok(targets.includes(`/${lang}/performance#${anchor}`));
  assert.ok(performance.includes(`id="${anchor}"`));
  for (const file of ["small.json", "run.sh", "shell/small.py", "shell/cases.py", "shell/suite.py"]) {
    assert.ok(links(performance).includes(`https://github.com${sourcePrefix}benchmark/performance/${file}`));
  }
  const nav = home.match(/<nav [^>]*VPNavBarMenu[^>]*>(.*?)<\/nav>/s)?.[1] ?? "";
  const sections = ["introduction", "file_system", "integration", "reference/jobs"];
  const routes = ["", ...sections, "prompts", "blog/"].map((slug) => `/${lang}/${slug}`);
  assert.deepEqual(links(nav), routes, `unexpected navigation for ${lang}`);

  const grouped = [];
  for (const entry of sections) {
    const html = await readFile(path.join(outputDir, lang, `${entry}.html`), "utf8");
    const sidebar = checkSidebar(html, entry);
    grouped.push(...links(sidebar));
  }
  const catalog = JSON.parse(await readFile(path.join(siteDir, ".generated/site/.vitepress", `agents-${lang}.json`), "utf8"));
  for (const [route, first] of [["prompts", "auto_memory"], ["reference/skills", "reme"]]) {
    const html = await readFile(path.join(outputDir, lang, route + ".html"), "utf8");
    const explorer = html.match(/<main class="explorer"[^>]*>(.*?)<\/main>/s)?.[1] ?? "";
    assert.ok(explorer.includes(`>${first}</h1>`), `missing initial explorer entry in ${route}`);
    assert.ok(sitemap.includes(`/${lang}/${route}<`));
    assert.ok(links(explorer).every(link => link.startsWith("#")), "explorer links must stay on the page");
    assert.equal((html.match(/class="language-switch"/g) ?? []).length, 1);
    const sidebar = checkSidebar(html, route);
    const headings = [...sidebar.matchAll(/<h2\b[^>]*>([^<]*)<\/h2>/g)].map(match => match[1]);
    assert.deepEqual(headings, lang === "zh"
      ? ["智能体", "技能", "工具"]
      : ["Agents", "Skills", "Tools"]);
    const categories = [...sidebar.matchAll(/<section class="VPSidebarItem level-1 collapsible([^"]*)"/g)];
    assert.deepEqual(categories.map(([, state]) => !state.includes("collapsed")),
      catalog.toolGroups.map(group => !!group.expanded), "unexpected initial Tool category state");
    const entries = ["agent", "skill"].flatMap(kind =>
      Object.keys(catalog[kind + "s"]).map(name => `/${lang}/${route}#${kind}/${name}` + (kind === "agent" ? "/query" : "")));
    const [, ...groups] = sidebar.split(/<h3\b/);
    assert.equal(groups.length, catalog.toolGroups.length);
    for (const [index, { text, names }] of catalog.toolGroups.entries()) {
      const group = groups[index];
      assert.ok(group.includes(`>${text}<span class="tool-count">${names.length}</span>`));
      const tools = names.map(name => `/${lang}/${route}#tool/${name}`);
      assert.deepEqual(links(group), tools, `unexpected links under ${text}`);
      entries.push(...tools);
    }
    assert.deepEqual(links(sidebar), entries, `unexpected prompt sidebar in ${route}`);
  }
  const guides = (await collectFiles(path.join(outputDir, lang)))
    .filter((file) => file.endsWith(".html") && !/^(index\.html|traffic\.html|prompts\.html|reference\/skills\.html|blog\/)/.test(file))
    .map((file) => pageUrl(path.posix.join(lang, file)));
  assert.deepEqual(grouped.sort(), guides.sort(), "each guide must appear in exactly one sidebar group");
  assert.ok(home.includes("GitHub Stars") && home.includes("Forks"));
  const map = home.match(/<figure [^>]*class="capabilities"[^>]*>(.*?)<\/figure>/s)?.[1] ?? "";
  const features = ["file_system", "connector", "quick_start", "context", "memory_search", "reminder"];
  assert.deepEqual(links(map), features.map((slug) => `/${lang}/${slug}`), `missing feature links for ${lang}`);
  const architecture = await readFile(path.join(outputDir, lang, "architecture.html"), "utf8");
  assert.match(architecture, /<img [^>]*data-diagram/);
  assert.ok(sitemap.includes(`/${lang}/architecture<`));
}
assert.doesNotMatch(await readFile(path.join(outputDir, "llms-full.txt"), "utf8"), /<(HomePage|TrafficPage) /);

const ChineseConfiguration = await readFile(path.join(outputDir, "zh/configuration.html"), "utf8");
assert.match(ChineseConfiguration, /搜索文档/);
assert.match(ChineseConfiguration, /复制 Markdown/);
assert.match(ChineseConfiguration, /在 GitHub 查看源文件/);

const jobReference = await readFile(path.join(outputDir, "en/reference/jobs.html"), "utf8");
assert.match(jobReference, /Job API Reference/);
assert.match(jobReference, /reme_shell/);

const outputFiles = new Set(await collectFiles(outputDir));
const missingLinks = [];
for (const relativePath of [...outputFiles].filter((file) => file.endsWith(".html"))) {
  const html = await readFile(path.join(outputDir, relativePath), "utf8");
  const currentUrl = new URL(pageUrl(relativePath), "https://reme.agentscope.io");
  const locale = currentUrl.pathname.match(/^\/(zh|en)\//)?.[1];
  if (locale) {
    const target = locale === "zh" ? "en" : "zh";
    if (currentUrl.pathname !== `/${locale}/` && currentUrl.pathname !== `/${locale}/traffic`) {
      await access(path.join(outputDir, currentUrl.pathname, "llms.txt"));
    }
    const alternate = currentUrl.pathname.replace(`/${locale}/`, `/${target}/`);
    const toggle = html.match(/<a [^>]*class="language-switch"[^>]*>/)?.[0] ?? "";
    assert.ok(toggle.includes(`href="${alternate}"`), `incorrect language switch on ${relativePath}`);
  }
  for (const match of html.matchAll(/<(?:a|img)\b[^>]*?\b(?:href|src)="([^"]+)"/g)) {
    const href = match[1].replaceAll("&amp;", "&");
    if (href.startsWith("#")) continue;
    const target = new URL(href, currentUrl);
    if (target.origin === "https://github.com" && target.pathname.startsWith(sourcePrefix + "docs/")) {
      const source = decodeURIComponent(target.pathname.slice(sourcePrefix.length));
      await access(path.join(siteDir, "..", source));
    }
    if (target.origin !== currentUrl.origin) continue;
    if (!routeExists(target.pathname, outputFiles)) missingLinks.push(`${relativePath}: ${href}`);
  }
}
assert.deepEqual(missingLinks, [], `missing internal links:\n${missingLinks.join("\n")}`);

console.log(`Verified ${requiredFiles.length} documentation build artifacts.`);
