// Smoke test for the live site: builds it the way the Pages workflow does (the play page with
// `node scripts/build-play.mjs`, then `python3 scripts/build_pages.py`), serves it locally and checks
// it in headless Chromium.
//
//   cd web && npm run check-site
//
// Checks: no console errors, page errors or failed requests; the social preview image and the
// Open Graph tags; the picker lists every showcase game; every game loads, steps forward and
// shows its players; games with an RL seat show the RL agent's options in the Reasoning tab; the link
// to the play page; Listen mode's buttons and voice files; the play page, which must load (the RL agent's weights included), show its intro, carry its own
// Open Graph tags and preview image, open a daily challenge by its link, and link back.
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const repo = resolve(fileURLToPath(new URL("..", import.meta.url)));
const site = mkdtempSync(join(tmpdir(), "handel-site-"));
execFileSync(process.execPath, [join(repo, "web", "scripts", "build-play.mjs")], { stdio: "inherit" });
execFileSync(process.execPath, [join(repo, "web", "scripts", "build-listen.mjs")], { stdio: "inherit" });
execFileSync("python3", [join(repo, "scripts", "build_pages.py"), site], { stdio: "inherit" });
const showcase = JSON.parse(readFileSync(join(site, "replays", "showcase.json"), "utf8"));

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".png": "image/png", ".mp3": "audio/mpeg",
  ".bin": "application/octet-stream" };
const server = createServer((req, res) => {
  let path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (path.endsWith("/")) path += "index.html";
  const file = normalize(join(site, path));
  if (!file.startsWith(site)) { res.writeHead(403).end(); return; }
  try { res.writeHead(200, { "content-type": TYPES[extname(file)] || "application/octet-stream" }).end(readFileSync(file)); }
  catch { res.writeHead(404).end(); }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}/`;

const problems = [];
const check = (ok, what) => { if (!ok) problems.push(what); };
const browser = await chromium.launch();
const tab = await browser.newPage();
tab.on("console", (m) => { if (m.type() === "error") problems.push(`console error: ${m.text()}`); });
tab.on("pageerror", (e) => problems.push(`page error: ${e.message}`));
tab.on("requestfailed", (r) => problems.push(`request failed: ${r.url()} (${r.failure()?.errorText})`));
tab.on("response", (r) => { if (r.status() >= 400) problems.push(`HTTP ${r.status()}: ${r.url()}`); });

try {
  // The landing page
  await tab.goto(base);
  await tab.waitForFunction(() => !/^Loading/.test(document.getElementById("meta-line").textContent), null, { timeout: 15000 });
  const og = await tab.locator('meta[property="og:image"]').getAttribute("content");
  check(!!og, "no og:image tag");
  const img = await tab.request.get(base + "social-preview.png");
  check(img.ok(), "social-preview.png is not served");
  const cards = await tab.locator("#games > *").count();
  check(cards === showcase.length, `picker shows ${cards} games, showcase.json lists ${showcase.length}`);

  // The play page, through the replay site's link
  check(await tab.locator("#play-link").getAttribute("href") === "play/", "no link to the play page in the header");
  await tab.click("#play-link");
  await tab.waitForFunction(() => window.__play !== undefined, null, { timeout: 20000 });
  check(await tab.locator("#intro").evaluate((d) => d.open), "the play page does not show its intro on a first visit");
  await tab.click("#intro-ok");
  check(await tab.locator("#players .player").count() >= 2, "the play page shows no players");
  const playOg = await tab.locator('meta[property="og:image"]').getAttribute("content");
  check(playOg === "https://zorzalabs.github.io/handel/play/social-preview.png", `play page og:image is ${playOg}`);
  check(await tab.locator('meta[name="robots"]').count() === 0, "the play page still asks not to be indexed");
  check((await tab.request.get(base + "play/social-preview.png")).ok(), "play/social-preview.png is not served");
  await tab.goto(base + "play/?daily=1");
  await tab.waitForFunction(() => window.__play !== undefined && window.__play.daily === 1, null, { timeout: 20000 });
  await tab.click('.footnote a[href="../"]');
  await tab.waitForFunction(() => !/^Loading/.test(document.getElementById("meta-line").textContent), null, { timeout: 15000 });
  check(new URL(tab.url()).pathname === "/", "the play page does not link back to the replays");

  // Listen mode: the buttons appear on the replay that has voices, and its files are served
  await tab.goto(`${base}?game=kielce`);
  await tab.waitForSelector(".listen-start:not([hidden])", { timeout: 15000 });
  const voices = await (await tab.request.get(base + "voices/kielce.json")).json();
  for (const file of new Set(voices.lines.map((x) => x.audio))) {
    check((await tab.request.get(base + "voices/" + file)).ok(), `voices/${file} is not served`);
  }

  // Every showcase game
  for (const g of showcase) {
    await tab.goto(`${base}?game=${encodeURIComponent(g.slug)}`);
    await tab.waitForFunction(() => document.getElementById("frame-label").textContent.trim() !== "", null, { timeout: 15000 });
    const before = await tab.locator("#frame-label").textContent();
    await tab.click("#btn-fwd");
    const after = await tab.locator("#frame-label").textContent();
    check(before !== after, `${g.slug}: stepping forward did not change the frame (${before})`);
    const players = await tab.locator("#players > *").count();
    check(players >= 2, `${g.slug}: ${players} players shown`);
    const doc = JSON.parse(readFileSync(join(site, "replays", g.file), "utf8"));
    if ((doc.timeline ?? []).length >= 2) {
      // The win-probability chart: one line per player, a hover tooltip, and a click jumps to that round.
      const series = await tab.locator("#chart svg path.series").count();
      check(await tab.locator("#chart-card").isVisible(), `${g.slug}: the win-probability chart is hidden`);
      check(series === doc.meta.players.length, `${g.slug}: chart has ${series} lines for ${doc.meta.players.length} players`);
      await tab.locator("#chart svg").scrollIntoViewIfNeeded();
      const box = await tab.locator("#chart svg").boundingBox();
      if (box) {
        await tab.mouse.move(box.x + box.width * 0.6, box.y + box.height / 2);
        check(await tab.locator("#tooltip").isVisible(), `${g.slug}: no tooltip when hovering the chart`);
        const label = await tab.locator("#frame-label").textContent();
        await tab.mouse.click(box.x + box.width * 0.6, box.y + box.height / 2);
        check((await tab.locator("#frame-label").textContent()) !== label, `${g.slug}: clicking the chart did not jump`);
        await tab.mouse.move(0, 0);
      }
    }
    if (doc.meta?.players?.some((p) => p.kind === "rl")) {
      await tab.click("#tab-think");
      const max = Number(await tab.locator("#scrubber").getAttribute("max"));
      let found = 0;
      for (let k = 1; k <= 20 && !found; k++) {
        await tab.locator("#scrubber").evaluate((el, v) => { el.value = String(v); el.dispatchEvent(new Event("input", { bubbles: true })); }, Math.floor((max * k) / 21));
        found = await tab.locator("#panel-think .note.rl").count();
      }
      check(found > 0, `${g.slug}: no RL options in the Reasoning tab`);
    }
  }
} catch (e) {
  problems.push(`check crashed: ${e.message}`);
} finally {
  await browser.close();
  server.close();
  rmSync(site, { recursive: true, force: true });
}

if (problems.length) {
  console.error(`replay site check FAILED (${problems.length}):\n- ` + problems.join("\n- "));
  process.exit(1);
}
console.log(`site check passed: ${showcase.length} replays and the play page, no errors`);
