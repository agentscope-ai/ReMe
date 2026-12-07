import { createReadStream, readdirSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { networkInterfaces } from "node:os";
import { join } from "node:path";
import { pipeline } from "node:stream";

const directory = process.argv[2];
if (!directory) {
  console.error("Usage: node serve-mobile.mjs <staging-directory>");
  process.exit(2);
}
const stagedFiles = new Set(
  readdirSync(directory, { withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => entry.name),
);
const addresses = new Set(
  Object.entries(networkInterfaces())
    .filter(([name]) => process.platform !== "darwin" || /^en\d+$/.test(name))
    .flatMap(([, interfaces]) => interfaces ?? [])
    .filter(({ family, internal }) => family === "IPv4" && !internal)
    .map(({ address }) => address),
);
if (!addresses.size) {
  console.error("Connect to Wi-Fi or Ethernet to share the builds.");
  process.exit(1);
}

const downloads = new Map(
  [
    [
      "ReMe-Studio-Android.apk",
      "Android APK",
      "application/vnd.android.package-archive",
    ],
    ["ReMe-Studio-iOS-Simulator.zip", "iOS Simulator ZIP", "application/zip"],
  ]
    .filter(([filename]) => stagedFiles.has(filename))
    .map(([filename, label, type]) => {
      const path = join(directory, filename);
      return [
        `/${filename}`,
        { filename, label, type, path, size: statSync(path).size },
      ];
    }),
);
if (!downloads.size) {
  console.error(
    "Stage ReMe-Studio-Android.apk or ReMe-Studio-iOS-Simulator.zip before serving.",
  );
  process.exit(1);
}
const links = [...downloads].map(
  ([url, { label }]) => `<li><a href="${url}">${label}</a></li>`,
);
const index = `<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ReMe Studio Downloads</title><h1>ReMe Studio Downloads</h1>
<ul>${links.join("")}</ul>
${downloads.has("/ReMe-Studio-iOS-Simulator.zip") ? "<p>The iOS ZIP is for Xcode Simulator.</p>" : ""}</html>`;

const server = createServer((request, response) => {
  response.setHeader("Cache-Control", "no-store");
  if (!addresses.has(request.socket.localAddress)) {
    response.writeHead(404).end();
    return;
  }
  if (request.method !== "GET" && request.method !== "HEAD") {
    response.writeHead(405, { Allow: "GET, HEAD" }).end();
    return;
  }
  if (request.url === "/") {
    response.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    response.end(request.method === "HEAD" ? undefined : index);
    return;
  }
  const file = downloads.get(request.url);
  if (!file) {
    response.writeHead(404).end();
    return;
  }
  response.writeHead(200, {
    "Content-Type": file.type,
    "Content-Length": file.size,
    "Content-Disposition": `attachment; filename="${file.filename}"`,
  });
  if (request.method === "HEAD") response.end();
  else pipeline(createReadStream(file.path), response, () => {});
});

server.listen(0, "0.0.0.0", () => {
  const { port } = server.address();
  console.log("Open on a device on the same network:");
  for (const address of addresses) {
    const base = `http://${address}:${port}`;
    console.log(`  Downloads: ${base}/`);
    for (const [url, { label }] of downloads)
      console.log(`  ${label}: ${base}${url}`);
  }
  console.log("Press Ctrl+C to stop sharing.");
});
