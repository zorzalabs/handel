// Browser check: opens parity/index.html in headless Chromium, which runs the policy and game checks
// in a Web Worker on the reference data in <fixtures dir> (states.json.gz, games.json.gz).
// Fails on any mismatch, on console or page errors, or if the page's main thread froze.
//
//   node parity/browser-parity.mjs <fixtures dir>
import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const MAX_MAIN_THREAD_GAP_MS = 1000; // the games take seconds, so a page that ran them on its main thread would show it
const root = resolve(fileURLToPath(new URL("..", import.meta.url)));
const fixtures = resolve(process.argv[2]);
const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript", ".gz": "application/gzip",
  ".bin": "application/octet-stream" };

const server = createServer((req, res) => {
  const url = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const [base, rel] = url.startsWith("/fixtures/") ? [fixtures, url.slice("/fixtures/".length)] : [root, url];
  const path = normalize(join(base, rel));
  if (!path.startsWith(base)) { res.writeHead(403).end(); return; }
  try {
    res.writeHead(200, { "content-type": TYPES[extname(path)] || "application/octet-stream" }).end(readFileSync(path));
  } catch { res.writeHead(404).end(); }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const origin = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch();
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
page.on("response", (r) => { if (r.status() >= 400) errors.push(`HTTP ${r.status()} ${r.url()}`); });
const t0 = Date.now();
await page.goto(`${origin}/parity/index.html`);
await page.waitForFunction(() => window.__result !== undefined, null, { timeout: 600_000 });
const result = await page.evaluate(() => window.__result);
const version = browser.version();
await browser.close();
server.close();

const g = result.games ?? {};
const checks = {
  "no errors": !result.error && errors.length === 0,
  "policy: same action as numpy on every state": result.policy?.ok === true,
  "games: every game identical": g.failure_count === 0 && g.games_identical === g.games && g.games > 0,
  "rollouts: same winners as Python": g.rollouts_compared > 0 && g.failure_count === 0,
  "page stayed responsive": result.main_thread_max_gap_ms <= MAX_MAIN_THREAD_GAP_MS,
};
console.log(JSON.stringify({ chromium: version, wall_ms: Date.now() - t0, checks, errors, result }, null, 2));
const ok = Object.values(checks).every(Boolean);
if (!ok) console.error("browser parity FAILED");
process.exit(ok ? 0 : 1);
