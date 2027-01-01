// Serves the replay viewer, for this computer and for a phone on the same Wi-Fi. Unlike Python's
// http.server it answers byte-range requests, which Safari on an iPhone needs to play audio.
//
//   node scripts/serve-viewer.mjs [port]        (npm run serve:viewer)
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import { networkInterfaces } from "node:os";
import { extname, join, normalize, sep } from "node:path";
import { fileURLToPath } from "node:url";

const VIEWER = fileURLToPath(new URL("../../viewer", import.meta.url));
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
  ".mp3": "audio/mpeg" };

/** Start a server for the viewer folder (and nothing outside it). Port 0 picks a free one. */
export async function serveViewer(port = 0, host = "127.0.0.1") {
  const server = createServer((req, res) => {
    let body, file;
    try {
      const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
      file = normalize(join(VIEWER, path.endsWith("/") ? path + "index.html" : path));
      if (!file.startsWith(VIEWER + sep)) { res.writeHead(403).end(); return; }
      body = readFileSync(file);
    } catch { res.writeHead(404).end(); return; }
    const headers = { "content-type": TYPES[extname(file)] ?? "application/octet-stream", "accept-ranges": "bytes", "cache-control": "no-cache" };
    const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? "");
    if (!range) { res.writeHead(200, { ...headers, "content-length": body.length }).end(body); return; }
    const from = Number(range[1]);
    const to = Math.min(range[2] ? Number(range[2]) : body.length - 1, body.length - 1);
    if (from > to) { res.writeHead(416, { "content-range": `bytes */${body.length}` }).end(); return; }
    res.writeHead(206, { ...headers, "content-range": `bytes ${from}-${to}/${body.length}`, "content-length": to - from + 1 })
      .end(body.subarray(from, to + 1));
  });
  await new Promise((ok, fail) => server.once("error", fail).listen(port, host, ok));
  return { port: server.address().port, close: () => server.close() };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const { port } = await serveViewer(Number(process.argv[2] ?? 8770), "0.0.0.0");
  console.log(`On this computer: http://localhost:${port}/`);
  for (const a of Object.values(networkInterfaces()).flat()) {
    if (a.family === "IPv4" && !a.internal) console.log(`On the same Wi-Fi: http://${a.address}:${port}/`);
  }
}
