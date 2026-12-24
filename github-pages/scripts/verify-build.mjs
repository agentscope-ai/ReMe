import { mapMarkdownTargets } from "../../docs/.vitepress/markdown-links.mjs";
import { publicPath, tabRoute } from "../../docs/.vitepress/routes.mjs";
import assert from "node:assert/strict";
import { access, readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defaultLanguage, languages, messages, nextLanguage } from "../../docs/.vitepress/i18n/index.mjs";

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

const indexGuides = ["indexes/full_text", "indexes/tags", "indexes/links", "indexes/context"];
const principles = [
  ["architecture"],
  ["memory_fs", "shell_engine", "python_engine"],
  ["indexes/overview", ...indexGuides],
  ["memory", "data_collection", "inbox_scheduling", "context_agent", "proactive"],
];
const manual = [
  ["guide", "integration", "mcp", "http_api"],
  ["file_system", "memory_files", "memory_search", "shell", "python"],
  ["context", "connector", "project_memory", "manage_agent", "reminder"],
  ["configuration", "model_config", "skill_config", "runtime", "reference/jobs"],
  ["deployment", "backup", "troubleshooting"],
];
const developers = [
  ["developers", "plugins/", "plugins/manifest"],
  ["plugins/harness_connector", "plugins/domain_context_agent", "plugins/storage_backend", "plugins/job_step"],
  ["plugins/testing"],
  ["plugins/auto-finance"],
  ["overview", "contributing"],
];
const research = [
  ["research"],
  ["papers/reme", "papers/expg", "papers/home"],
  ["benchmarks/longmemeval", "benchmarks/beam"],
  ["benchmarks/memlens", "benchmarks/mobilemem"],
  ["benchmarks/pibench"],
  ["performance"],
];
const quickStart = ["introduction", "installation", "quick_start", "quick_start_agent", "quick_start_context"];
const aliases = new Map();
for (const lang of languages) {
  aliases.set(`${lang}/start/index.html`, `/${lang}/start/introduction`);
}
function canonicalHtml(file) {
  const html = publicPath(file + ".md").replace(/\.md$/, ".html");
  if (html !== file + ".html") aliases.set(file + ".html", pageUrl(html));
  return html;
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
  ...languages.flatMap((lang) => [
    "index", "overview", ...research.flat(), "traffic", ...quickStart, ...principles.flat(), ...manual.flat(),
    "developers", "plugins/manifest", "plugins/job_step", "plugins/testing",
    "plugins/storage_backend", "plugins/index", "plugins/harness_connector", "plugins/domain_context_agent",
    "plugins/auto-finance", "contributing", "blog/index", "blog/reme5", "reference/skills", "prompts",
  ].map((page) => canonicalHtml(`${lang}/${page}`))),
  ...languages.map(lang => `${lang}/guide/configuration/llms.txt`),
  ...languages.map(lang => `${lang}/start/index.html`),
];

for (const relativePath of requiredFiles) await access(path.join(outputDir, relativePath));

assert.equal((await readFile(path.join(outputDir, "CNAME"), "utf8")).trim(), "reme.agentscope.io");

const homepage = await readFile(path.join(outputDir, "index.html"), "utf8");
assert.ok(homepage.includes(`http-equiv="refresh" content="0; url=/${defaultLanguage}/"`));
for (const lang of languages) assert.ok(homepage.includes(`href="/${lang}/"`));

const sitemap = await readFile(path.join(outputDir, "sitemap.xml"), "utf8");
assert.ok(sitemap.includes("<lastmod>"), "sitemap must include canonical-source update times");
assert.ok(!sitemap.includes("<loc>https://reme.agentscope.io/</loc>"), "root redirect must not be indexed");
assert.ok(!sitemap.includes('hreflang="zh-CN" href="https://reme.agentscope.io/"'), "root must not duplicate zh-CN");

assert.ok(sitemap.includes("/en/guide/file_system<"), "the file system guide must be indexed");

function links(html) {
  return [...html.matchAll(/<a\b[^>]*href="([^"]+)"/g)].map(([, href]) => href);
}

for (const lang of languages) {
  const text = messages[lang];
  const home = await readFile(path.join(outputDir, lang, "index.html"), "utf8");
  assert.ok(home.includes(`<html lang="${text.locale.lang}"`));
  assert.ok(home.includes(`<h1>${text.home.headline}<span>${text.home.emphasis}</span></h1>`));
  assert.ok(home.includes(`aria-label="${text.search.button}"`));
  assert.ok(home.includes('href="#context"') && home.includes('id="context"'));
  assert.match(home, /<div class="context-query"[^>]*>.*?<code>reme list_context type=project project_name=mailer<\/code>/s);
  assert.doesNotMatch(home, /<details\b[^>]*class="note-source"/);
  for (const example of Object.values(text.home.scopes)) assert.ok(home.includes(example.name));
  for (const label of [text.home.scopes.project.action, text.home.copyQuery, text.home.filesTitle, text.demo.verify.title, text.demo.start, text.demo.notes]) {
    assert.ok(home.includes(label), `missing homepage example for ${lang}: ${label}`);
  }
  const bodyLinks = (html) => links(html.match(/<main\b[^>]*>(.*?)<\/main>/s)?.[1] ?? "");
  const homeLinks = bodyLinks(home);
  const context = home.match(/<section id="context"[^>]*>(.*?)<\/section>/s)?.[1] ?? "";
  assert.ok(links(context).includes(`/${lang}/start/quick_start_context`), `missing context tutorial in ${lang}`);
  for (const guide of ["introduction", "quick_start", "quick_start_agent", "reminder", "plugins/"]) {
    assert.ok(homeLinks.includes(`/${lang}/${tabRoute(guide)}`), `missing home link to ${lang}/${guide}`);
  }
  const installation = await readFile(path.join(outputDir, lang, "start/installation.html"), "utf8");
  const archive = `https://github.com/agentscope-ai/ReMe/archive/${sourceRef}.zip`;
  assert.ok(bodyLinks(installation).includes(archive), `wrong source archive for ${lang}`);
  const markdown = await readFile(path.join(outputDir, lang, "start/installation/llms.txt"), "utf8");
  assert.ok(markdown.includes(`(${archive})`), `wrong source archive in ${lang} Markdown`);
  const overview = await readFile(path.join(outputDir, lang, "developers/overview.html"), "utf8");
  assert.match(overview, /<img [^>]*data-diagram[^>]*reme-overview-animated/);
  assert.doesNotMatch(overview, /<img [^>]*data-diagram[^>]*reme_logo/);
  const contributing = await readFile(path.join(outputDir, lang, "developers/contributing.html"), "utf8");
  const other = nextLanguage(lang);
  assert.ok(bodyLinks(contributing).includes(`/${other}/developers/contributing`), `missing translated guide for ${lang}`);
  assert.ok(bodyLinks(overview).includes(`/${lang}/developers/contributing`), `missing contributing link for ${lang}`);
  const performance = await readFile(path.join(outputDir, lang, "research/performance.html"), "utf8");
  const anchor = lang === "zh" ? "复现实验" : "reproduce";
  const targets = links(overview).map((link) => decodeURI(link));
  assert.ok(targets.includes(`/${lang}/research/performance`));
  assert.ok(targets.includes(`/${lang}/research/performance#${anchor}`));
  assert.ok(performance.includes(`id="${anchor}"`));
  for (const file of ["small.json", "run.sh", "shell/small.py", "shell/cases.py", "shell/suite.py"]) {
    assert.ok(links(performance).includes(`https://github.com${sourcePrefix}benchmark/performance/${file}`));
  }
  const nav = home.match(/<nav [^>]*VPNavBarMenu[^>]*>(.*?)<\/nav>/s)?.[1] ?? "";
  const sections = ["introduction", "guide", "architecture", "developers"];
  const routes = [...sections, "prompts", "research", "blog/"].map((slug) => `/${lang}/${tabRoute(slug)}`);
  assert.deepEqual(links(nav), routes, `unexpected navigation for ${lang}`);
  const tabLabels = [...nav.matchAll(/<a\b[^>]*>.*?<span\b[^>]*>([^<]+)<\/span>.*?<\/a>/gs)]
    .map(([, label]) => label.replaceAll("&amp;", "&"));
  assert.deepEqual(tabLabels, ["start", "guide", "principles", "developers", "prompts", "research", "blog"]
    .map(key => text.nav[key]), `unexpected tab labels for ${lang}`);

  const grouped = [];
  for (const entry of [...sections, "research"]) {
    const html = await readFile(path.join(outputDir, lang, tabRoute(entry) + (entry.endsWith("/") ? "index.html" : ".html")), "utf8");
    const sidebar = checkSidebar(html, entry);
    for (const route of links(sidebar).filter(link => !link.includes("#"))) {
      const file = route.endsWith("/") ? route + "index.html" : route + ".html";
      const child = await readFile(path.join(outputDir, file), "utf8");
      assert.deepEqual(links(checkSidebar(child, route)), links(sidebar), `wrong sidebar for ${route}`);
    }
    if (entry === "introduction") {
      assert.deepEqual(links(sidebar), quickStart.map((slug) => `/${lang}/${tabRoute(slug)}`));
    }
    if (entry === "guide") {
      const targets = bodyLinks(html).map(href => href.split("#")[0]);
      for (const slug of manual.flat().slice(1)) {
        assert.ok(targets.includes(`/${lang}/${tabRoute(slug)}`), `missing guide link to ${lang}/${slug}`);
      }
      assert.ok(sitemap.includes(`/${lang}/guide<`));
    }
    const expected = { guide: manual, architecture: principles, developers, research }[entry];
    if (expected) {
      const groups = sidebar.split(/<h2\b/).slice(1).map(links);
      assert.deepEqual(groups, expected.map(group => group.map(slug => `/${lang}/${tabRoute(slug)}`)));
    }
    if (entry === "research") {
      const anchors = ["papers", "memory-benchmarks", "file-system-performance"];
      for (const slug of research.flat().slice(1)) {
        assert.ok(bodyLinks(html).includes(`/${lang}/${tabRoute(slug)}`), `missing overview link to ${slug}`);
      }
      for (const id of anchors) assert.ok(html.includes(`id="${id}"`), `missing research section ${id}`);
    }
    grouped.push(...links(sidebar).filter(link => !link.includes("#")));
  }
  const catalog = JSON.parse(await readFile(path.join(siteDir, ".generated/site/.vitepress", `agents-${lang}.json`), "utf8"));
  for (const [route, first] of [["prompts", "auto_memory"], ["prompts/skills", "reme-cli"]]) {
    const html = await readFile(path.join(outputDir, lang, route + ".html"), "utf8");
    const explorer = html.match(/<main class="explorer"[^>]*>(.*?)<\/main>/s)?.[1] ?? "";
    const help = explorer.match(/<details class="prompt-guide"[^>]*>(.*?)<\/details>/s)?.[1] ?? "";
    assert.ok(help.includes(text.prompt.guide.title));
    const guide = route === "prompts/skills" ? "start/quick_start_agent#skill" : "guide/manage_agent#task";
    assert.deepEqual(links(help), [`/${lang}/${guide}`]);
    const panels = explorer.replace(help, "");
    if (route === "prompts/skills") {
      const { frontmatter, html: body } = catalog.skills[first];
      assert.ok(explorer.includes(`>${first}</strong>`));
      assert.deepEqual(links(panels), [`#skill/${first}`, `#skill/${first}/source`]);
      assert.match(explorer, /<dl class="frontmatter"/);
      assert.equal(explorer.split(frontmatter.description).length, 2, "show the Skill description once");
      assert.ok(explorer.includes(body), "render the Skill body as Markdown");
      assert.ok(explorer.includes(text.common.copyMarkdown));
    } else {
      assert.ok(explorer.includes(`>${first}</h1>`), `missing initial explorer entry in ${route}`);
      assert.ok(explorer.includes(catalog.agents[first].panels.query.html), "render the initial agent query");
      assert.ok(!explorer.includes('class="note"'));
      assert.ok(links(panels).includes(`#agent/${first}/query/source`));
    }
    assert.ok(sitemap.includes(`/${lang}/${route}<`));
    assert.ok(links(panels).every(link => link.startsWith("#")), "panel links must stay on the page");
    assert.equal((html.match(/class="language-switch"/g) ?? []).length, 1);
    const sidebar = checkSidebar(html, route);
    const headings = [...sidebar.matchAll(/<h2\b[^>]*>([^<]*)<\/h2>/g)].map(match => match[1]);
    assert.deepEqual(headings, [text.groups.agents, text.groups.skills, text.groups.tools]);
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
    .filter((file) => !aliases.has(lang + "/" + file) && file.endsWith(".html") && !/^(index\.html|traffic\.html|prompts\.html|prompts\/skills\.html|blog\/)/.test(file))
    .map((file) => pageUrl(path.posix.join(lang, file)));
  assert.deepEqual(grouped.sort(), guides.sort(), "each guide must appear in exactly one sidebar group");
  assert.ok(home.includes(text.home.stars) && home.includes(text.home.forks));
  const map = home.match(/<figure [^>]*class="capabilities"[^>]*>(.*?)<\/figure>/s)?.[1] ?? "";
  const features = [
    "file_system", "connector", "shell", "context_agent", "python", "context", "memory_search", "reminder",
  ];
  assert.deepEqual(links(map), features.map((slug) => `/${lang}/${tabRoute(slug)}`), `missing feature links for ${lang}`);
  for (const key of features) {
    assert.ok(map.includes(text.home.features[key]), `missing feature label for ${lang}/${key}`);
  }
  assert.ok(home.includes(text.home.layerTitle));
  const architecture = await readFile(path.join(outputDir, lang, "principles/architecture.html"), "utf8");
  assert.match(architecture, /<img [^>]*data-diagram/);
  const architectureLinks = bodyLinks(architecture).map(href =>
    new URL(href, `https://docs.local/${lang}/principles/architecture`).pathname
  );
  for (const slug of principles.slice(1).flat()) {
    assert.ok(architectureLinks.includes(`/${lang}/${tabRoute(slug)}`), `missing architecture link to ${lang}/${slug}`);
  }
  assert.ok(sitemap.includes(`/${lang}/principles/architecture<`));

  const configuration = await readFile(path.join(outputDir, lang, "guide/configuration.html"), "utf8");
  for (const label of [text.search.button, text.common.copyMarkdown, text.common.sourceLink]) {
    assert.ok(configuration.includes(label), `Missing ${lang} guide label: ${label}`);
  }
  const jobReference = await readFile(path.join(outputDir, lang, "guide/reference/jobs.html"), "utf8");
  assert.ok(jobReference.includes(text.jobs.title));
  assert.match(jobReference, /reme_shell/);
}
assert.doesNotMatch(await readFile(path.join(outputDir, "llms-full.txt"), "utf8"), /<(HomePage|TrafficPage) /);

const outputFiles = new Set(await collectFiles(outputDir));
const missingLinks = [];
const fragments = [];
const anchors = new Map();
for (const relativePath of [...outputFiles].filter((file) => file.endsWith(".html"))) {
  const html = await readFile(path.join(outputDir, relativePath), "utf8");
  if (aliases.has(relativePath)) {
    const target = aliases.get(relativePath);
    const textAt = route => readFile(path.join(outputDir, route, "llms.txt"), "utf8");
    assert.equal(await textAt(pageUrl(relativePath)), await textAt(target), relativePath);
    assert.ok(html.includes(`location.replace("${target}" + location.search + location.hash)`), relativePath);
    assert.ok(!sitemap.includes(`.io${pageUrl(relativePath)}<`), relativePath);
    continue;
  }
  assert.doesNotMatch(html, /class="(?:last-updated|VPDocFooterLastUpdated)\b/, relativePath);
  const currentUrl = new URL(pageUrl(relativePath), "https://reme.agentscope.io");
  const pageIds = new Set([...html.matchAll(/<[^>]*\sid="([^"]+)"/g)].map(match => match[1]));
  anchors.set(currentUrl.pathname, pageIds);
  const locale = currentUrl.pathname.split("/")[1];
  // The explorer renders one entry at a time, so its other tabs have no static element IDs.
  if (["prompts", "prompts/skills"].includes(currentUrl.pathname.split("/").slice(2).join("/"))) {
    const catalog = JSON.parse(await readFile(path.join(siteDir, ".generated/site/.vitepress", `agents-${locale}.json`), "utf8"));
    for (const kind of ["agent", "skill", "tool"]) {
      for (const [name, entry] of Object.entries(catalog[kind + "s"])) {
        for (const panel of ["", ...Object.keys(entry.panels ?? {})]) {
          const anchor = [kind, name, panel].filter(Boolean).join("/");
          pageIds.add(anchor);
          pageIds.add(anchor + "/source");
        }
      }
    }
  }
  if (languages.includes(locale)) {
    const target = nextLanguage(locale);
    if (currentUrl.pathname !== `/${locale}/` && currentUrl.pathname !== `/${locale}/traffic`) {
      await access(path.join(outputDir, currentUrl.pathname, "llms.txt"));
    }
    const alternate = currentUrl.pathname.replace(`/${locale}/`, `/${target}/`);
    const toggle = html.match(/<a [^>]*class="language-switch"[^>]*>/)?.[0] ?? "";
    assert.ok(toggle.includes(`href="${alternate}"`), `incorrect language switch on ${relativePath}`);
    assert.ok(toggle.includes(`aria-label="${messages[target].locale.switchTo}"`));
  }
  for (const match of html.matchAll(/<(?:a|img)\b[^>]*?\b(?:href|src)="([^"]+)"/g)) {
    const href = match[1].replaceAll("&amp;", "&");
    const target = new URL(href, currentUrl);
    if (target.origin === "https://github.com" && target.pathname.startsWith(sourcePrefix)) {
      const source = decodeURIComponent(target.pathname.slice(sourcePrefix.length));
      await access(path.join(siteDir, "..", source));
    }
    if (target.origin !== currentUrl.origin) continue;
    if (target.hash) fragments.push({ relativePath, href, target });
    const linked = target.pathname.slice(1) + (target.pathname.endsWith("/") ? "index.html" : ".html");
    if (aliases.has(linked) || !routeExists(target.pathname, outputFiles)) missingLinks.push(`${relativePath}: ${href}`);
  }
}
// Validate links in the text a reader copies or passes to an agent, including mirrors and old addresses.
const fullText = await readFile(path.join(outputDir, "llms-full.txt"), "utf8");
const siteIndex = await readFile(path.join(outputDir, "llms.txt"), "utf8");
const urls = [];
mapMarkdownTargets(siteIndex, href => { urls.push(new URL(href)); return href; });
const exported = [...anchors.keys()].filter(route => {
  const [, locale, slug] = route.split("/");
  return languages.includes(locale) && slug && slug !== "traffic";
});
assert.deepEqual(urls.map(url => url.pathname).sort(), exported.sort(), "one text export per guide");
for (const url of urls) {
  const relativePath = path.posix.join(url.pathname, "llms.txt");
  const pageText = await readFile(path.join(outputDir, relativePath), "utf8");
  assert.ok(fullText.includes(pageText), relativePath);
  const targets = [];
  mapMarkdownTargets(pageText, href => { targets.push(href); return href; });
  for (const href of targets) {
    assert.ok(URL.canParse(href), `${relativePath}: relative URL ${href}`);
    const target = new URL(href);
    if (target.origin === url.origin) {
      if (!anchors.has(target.pathname)) missingLinks.push(`${relativePath}: ${href}`);
      if (target.hash) fragments.push({ relativePath, href, target });
    }
    const rawPrefix = `/agentscope-ai/ReMe/${sourceRef}/`;
    const prefix = target.hostname === "raw.githubusercontent.com" ? rawPrefix
      : target.hostname === "github.com" ? sourcePrefix : null;
    if (prefix && target.pathname.startsWith(prefix)) {
      await access(path.join(siteDir, "..", decodeURIComponent(target.pathname.slice(prefix.length))));
    }
  }
}
for (const { relativePath, href, target } of fragments) {
  if (!anchors.get(target.pathname)?.has(decodeURIComponent(target.hash.slice(1)))) {
    missingLinks.push(`${relativePath}: ${href} (missing anchor)`);
  }
}
assert.deepEqual(missingLinks, [], `missing internal links:\n${missingLinks.join("\n")}`);

console.log(`Verified ${requiredFiles.length} documentation build artifacts.`);
