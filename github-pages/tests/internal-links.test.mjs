import assert from "node:assert/strict";
import test from "node:test";
import { findBrokenLinks } from "../scripts/internal-links.mjs";

test("checks same-page fragments instead of skipping them", () => {
  const pages = new Map([["en/guide.html", '<h2 id="setup">Setup</h2><a href="#setup">OK</a><a href="#removed">Broken</a>']]);
  assert.deepEqual(findBrokenLinks(pages), ["en/guide.html: #removed (missing fragment)"]);
});

test("checks the destination page for relative and absolute fragment links", () => {
  const pages = new Map([
    ["en/start.html", '<h2 id="local"></h2><a href="./guide#local">Broken</a><a href="/en/guide#setup">OK</a>'],
    ["en/guide.html", '<h2 id="setup">Setup</h2>'],
  ]);
  assert.deepEqual(findBrokenLinks(pages), ["en/start.html: ./guide#local (missing fragment)"]);
});

test("resolves root, directory, explicit HTML, query strings and relative routes", () => {
  const pages = new Map([
    ["index.html", '<a href="/en/#intro">OK</a>'],
    ["en/index.html", '<h2 id="intro"></h2><a href="guide.html?lang=en#setup">OK</a>'],
    ["en/guide.html", '<h2 id="setup"></h2><a href="../#home">OK</a><a href="./#intro">OK</a>'],
  ]);
  pages.set("index.html", pages.get("index.html") + '<h1 id="home">Home</h1>');
  assert.deepEqual(findBrokenLinks(pages), []);
});

test("decodes Unicode URL fragments and HTML attribute entities", () => {
  const pages = new Map([
    ["zh/guide.html", '<h2 id="环境变量"></h2><h2 id="a&b"></h2><a href="#%E7%8E%AF%E5%A2%83%E5%8F%98%E9%87%8F">OK</a><a href="#a&amp;b">OK</a>'],
  ]);
  assert.deepEqual(findBrokenLinks(pages), []);
});

test("matches IDs case-sensitively and supports named anchors and top", () => {
  const pages = new Map([
    ["guide.html", '<h2 id="Setup"></h2><a name="legacy"></a><a href="#legacy">OK</a><a href="#TOP">Top</a><a href="#setup">Broken</a>'],
  ]);
  assert.deepEqual(findBrokenLinks(pages), ["guide.html: #setup (missing fragment)"]);
});

test("ignores empty and text-only fragments but validates a preceding element fragment", () => {
  const pages = new Map([
    ["guide.html", '<h2 id="setup"></h2><a href="#">Top</a><a href="#:~:text=example">Text</a><a href="#setup:~:text=example">OK</a><a href="#gone:~:text=example">Broken</a>'],
  ]);
  assert.deepEqual(findBrokenLinks(pages), ["guide.html: #gone:~:text=example (missing fragment)"]);
});

test("does not check external sites or non-HTTP schemes", () => {
  const pages = new Map([
    ["guide.html", '<a href="https://example.com/#missing">External</a><a href="//example.com/#missing">External</a><a href="mailto:test@example.com">Email</a><a href="tel:123">Phone</a>'],
  ]);
  assert.deepEqual(findBrokenLinks(pages), []);
});

test("reports missing routes and malformed URL encoding without crashing", () => {
  const pages = new Map([
    ["guide.html", '<a href="missing#setup">Missing</a><a href="#%invalid">Invalid</a><a href="/%invalid">Invalid</a>'],
  ]);
  assert.deepEqual(findBrokenLinks(pages), [
    "guide.html: missing#setup (missing target)",
    "guide.html: #%invalid (invalid URL or encoding)",
    "guide.html: /%invalid (invalid URL or encoding)",
  ]);
});

test("checks asset existence without treating SVG or PDF fragments as HTML IDs", () => {
  const pages = new Map([["guide.html", '<a href="/figure.svg#icon">SVG</a><a href="/guide.pdf#page=2">PDF</a>']]);
  assert.deepEqual(findBrokenLinks(pages, new Set(["guide.html", "figure.svg", "guide.pdf"])), []);
});

test("ignores apparent links and IDs inside comments, scripts and templates", () => {
  const pages = new Map([
    ["guide.html", `<!-- <a href="#comment">Not a link</a> --><script>const html = '<a href="#script">Not a link</a>';</script><template><h2 id="inert"></h2></template><a href="#inert">Broken</a>`],
  ]);
  assert.deepEqual(findBrokenLinks(pages), ["guide.html: #inert (missing fragment)"]);
});
