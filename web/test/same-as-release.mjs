// Plays the same games on the released play page (a git tag, v1.1.0 by default) and on this build,
// with the same clicks, and checks that they look and behave the same: at every
// checkpoint the screenshots must be identical pixel for pixel, the page's HTML and its saved game
// and stats byte for byte. (Headless Chromium on CI now and then rounds an anti-aliased curve, such as a
// rounded corner, a step or two differently between two runs of the same page: up to 50 pixels off by at
// most 3 in a colour channel are reported, not failed. Anything more is a difference.) Checkpoints: the intro, a game a few rounds in, the trade composer, an
// opponent's answer, the game log, a reload, the end screen, the setup dialog, a daily challenge, a
// shared link, and the same on a phone. Differing screenshots are written to --out (default: a temp
// folder) so they can be looked at. A checkpoint changed on purpose since that release is named with
// --expect "<scenario> / <checkpoint>" (as the failures name it): its HTML, test hooks and screenshot may
// differ, and are listed and written to --out; its saved game and stats must still be the same.
//
//   node test/same-as-release.mjs [--tag v1.1.0] [--release <built dist/play of the release>] [--out <dir>]
//                                 [--expect "desktop / setup dialog"]...
import { execFileSync } from "node:child_process";
import { createServer } from "node:http";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, devices } from "playwright";

const args = process.argv.slice(2);
const opt = (name) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : undefined; };
/** Checkpoints changed on purpose since the release. */
const expected = new Set(args.flatMap((a, i) => (args[i - 1] === "--expect" ? [a] : [])));
const tag = opt("--tag") ?? "v1.1.0";
const web = resolve(fileURLToPath(new URL("..", import.meta.url)));
const repo = resolve(web, "..");
const out = resolve(opt("--out") ?? mkdtempSync(join(tmpdir(), "handel-same-")));
const current = join(web, "dist", "play");
if (!existsSync(join(current, "play.js"))) throw new Error("build this page first: npm run build:play");

/** Build the tagged release's play page in a temporary worktree (sharing this checkout's node_modules). */
function buildRelease() {
  const dir = mkdtempSync(join(tmpdir(), "handel-release-"));
  rmSync(dir, { recursive: true });
  execFileSync("git", ["-C", repo, "worktree", "add", "--detach", dir, tag], { stdio: "ignore" });
  try {
    symlinkSync(join(web, "node_modules"), join(dir, "web", "node_modules"));
    execFileSync("node", ["scripts/build-play.mjs"], { cwd: join(dir, "web"), stdio: "ignore" });
    const keep = mkdtempSync(join(tmpdir(), "handel-release-play-"));
    execFileSync("cp", ["-R", join(dir, "web", "dist", "play") + "/.", keep]);
    return keep;
  } finally {
    execFileSync("git", ["-C", repo, "worktree", "remove", "--force", dir], { stdio: "ignore" });
  }
}
const released = opt("--release") ? resolve(opt("--release")) : buildRelease();

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".bin": "application/octet-stream" };
/** One server for both builds, so they run at the same address (it is in share links); `site.root` picks the build. */
const site = { root: released };
async function serve() {
  const server = createServer((req, res) => {
    const root = site.root;
    const url = decodeURIComponent(new URL(req.url, "http://x").pathname);
    const path = normalize(join(root, url === "/" ? "index.html" : url));
    if (!path.startsWith(root)) { res.writeHead(403).end(); return; }
    try { res.writeHead(200, { "content-type": TYPES[extname(path)] || "application/octet-stream" }).end(readFileSync(path)); }
    catch { res.writeHead(404).end(); }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return { server, origin: `http://127.0.0.1:${server.address().port}` };
}

const browser = await chromium.launch();
const STILL = "*, *::before, *::after { transition: none !important; animation: none !important; caret-color: transparent !important; }";
/** Before the page's own code: no animations, and the same "random" seeds (the setup dialog suggests one) on both builds. */
const BEFORE_LOAD = `(() => {
  let x = 12345;
  crypto.getRandomValues = (a) => { for (let i = 0; i < a.length; i++) { x = (x * 1103515245 + 12345) >>> 0; a[i] = x; } return a; };
  const still = () => { const st = document.createElement("style"); st.textContent = ${JSON.stringify(STILL)}; document.documentElement.append(st); };
  if (document.documentElement) still(); else document.addEventListener("readystatechange", still, { once: true });
})();`;

/**
 * Run one scenario on a page of the given build and return its checkpoints: { name, png, html, storage }.
 * The scenario only clicks and reads, so both builds get exactly the same inputs.
 */
async function record(origin, scenario, device) {
  const ctx = await browser.newContext(device ?? { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1, colorScheme: "light" });
  await ctx.addInitScript(BEFORE_LOAD);
  const page = await ctx.newPage();
  const errors = [], external = [];
  page.on("pageerror", (e) => errors.push(`page error: ${e}`));
  page.on("console", (m) => { if (m.type() === "error") errors.push(`console error: ${m.text()}`); });
  page.on("request", (r) => { if (!r.url().startsWith(origin)) external.push(r.url()); });
  const points = [];
  const t = {
    page,
    async open(path) {
      await page.goto(origin + path);
      await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
    },
    async settle() {
      // the win-probability worker answers in the background: wait until it has nothing left to add
      let last = -1;
      for (let same = 0; same < 4;) {
        await page.waitForTimeout(400);
        const n = await page.evaluate(() => window.__play.timeline.length);
        same = n === last ? same + 1 : 0;
        last = n;
      }
      await page.mouse.move(0, 0);
    },
    async point(name) {
      await t.settle();
      const html = await page.evaluate(() => document.documentElement.outerHTML);
      const storage = await page.evaluate(() => JSON.stringify(Object.entries(localStorage).sort()));
      const state = await page.evaluate(() => JSON.stringify({ keys: Object.keys(window.__play).sort(), moves: window.__play.game.moves }));
      // a checkpoint is taken once the page has stopped painting: two screenshots in a row the same
      let png = await page.screenshot({ fullPage: true });
      for (let i = 0; i < 10; i++) {
        await page.waitForTimeout(250);
        const again = await page.screenshot({ fullPage: true });
        if (again.equals(png)) break;
        png = again;
      }
      points.push({ name, png, html, storage, state });
    },
    play: () => page.evaluate(() => {
      const p = window.__play, s = p.game.state;
      return { round: s.round, phase: s.phase, waiting: p.game.waiting, over: p.game.over, roll: p.waitingForRoll, outcome: p.outcome?.verdict ?? null };
    }),
    async click(re) {
      const b = page.locator("#actions button:enabled", { hasText: re }).first();
      if (await b.count()) { await b.click(); return true; }
      return false;
    },
    async autoplay(until, max = 20000) {
      for (let i = 0; i < max; i++) {
        const st = await t.play();
        if (until(st) || st.over) return st;
        if (!st.waiting && !st.roll) { await page.waitForTimeout(20); continue; }
        if (await t.click(/^Roll the dice|^Buy for|^Roll for doubles|^End turn|^Roll again|^Reject/)) continue;
        if (await t.click(/^Mortgage|^Sell a building/)) continue;
        await page.waitForTimeout(20);
      }
      throw new Error("autoplay did not reach its goal");
    },
  };
  try { await scenario(t); }
  finally { await ctx.close(); }
  return { points, errors, external };
}

const SEED = 20261217;
const scenarios = {
  async desktop(t) {
    const { page } = t;
    await t.open(`/?seed=${SEED}`);
    await t.point("intro");
    await page.click("#intro-ok");
    await page.selectOption("#speed", "instant");
    await t.autoplay((x) => x.round >= 6 && x.waiting && x.phase === 2);
    await page.selectOption("#speed", "normal");
    await t.point("round 6");
    // a trade: the first square of the second opponent, for 20 fl
    await t.click(/^Propose a trade/);
    await page.selectOption("#composer-partner", "2");
    const box = page.locator("#composer-get input").first();
    if (await box.count()) await box.check();
    await page.fill("#composer-cash", "20");
    await page.locator("#composer-cash").dispatchEvent("input");
    await t.point("trade composer");
    if (await page.locator("#composer-send").isEnabled()) {
      await page.click("#composer-send");
      await page.waitForFunction(() => window.__play.outcome !== null, null, { timeout: 30_000 });
      await page.waitForFunction(() => window.__play.game.waiting, null, { timeout: 30_000 });
    } else {
      await page.click("#composer button[value=cancel]");
    }
    await t.point("answer to the offer");
    await page.click("#tab-log");
    await t.point("game log");
    await page.reload();
    await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
    await t.point("after a reload");
    await page.selectOption("#speed", "instant");
    await t.autoplay(() => false);
    await page.waitForSelector("#end[open]", { timeout: 10_000 });
    await t.point("end screen");
    await page.click("#end button[value=close]");
    await page.click("#btn-new");
    await page.check('input[name="mode"][value="free"]');
    await t.point("setup dialog");
    await page.locator("#seat-list select").last().selectOption("always_buy");
    await page.fill("#seed-input", "42");
    await page.locator("#seed-input").dispatchEvent("input");
    await page.click("#setup-start");
    await page.waitForFunction(() => window.__play.game.seed === 42, null, { timeout: 10_000 });
    await t.point("free game");
  },
  async daily(t) {
    await t.open("/?daily=1");
    await t.point("daily intro");
    await t.page.click("#intro-ok");
    await t.page.selectOption("#speed", "instant");
    await t.autoplay((x) => x.round >= 3 && x.waiting);
    await t.point("daily round 3");
  },
  async link(t) {
    await t.open("/?seed=5&seats=random,you,always_buy");
    await t.page.click("#intro-ok");
    await t.page.selectOption("#speed", "instant");
    await t.autoplay((x) => x.round >= 4 && x.waiting);
    await t.point("shared link");
  },
  async phone(t) {
    await t.open(`/?seed=${SEED + 1}`);
    await t.point("phone intro");
    await t.page.click("#intro-ok");
    await t.page.selectOption("#speed", "instant");
    await t.autoplay((x) => x.round >= 5 && x.waiting);
    await t.point("phone round 5");
  },
};

const problems = [];
let compared = 0;
const rounding = []; // checkpoints whose screenshots differ only by rounding at anti-aliased edges
const changed = []; // checkpoints named with --expect, and what differs in them
const ROUNDING = { pixels: 50, max: 3 };

/** How two screenshots of the same size differ: pixels that differ, and the largest difference in a channel. */
async function pixelDiff(a, b) {
  const page = await browser.newPage();
  try {
    return await page.evaluate(async ([x, y]) => {
      const load = async (b64) => { const img = new Image(); img.src = "data:image/png;base64," + b64; await img.decode(); return img; };
      const [ia, ib] = [await load(x), await load(y)];
      if (ia.width !== ib.width || ia.height !== ib.height) return { pixels: -1, max: 255 };
      const data = (img) => {
        const c = new OffscreenCanvas(img.width, img.height), g = c.getContext("2d", { colorSpace: "srgb" });
        g.drawImage(img, 0, 0);
        return g.getImageData(0, 0, img.width, img.height).data;
      };
      const [da, db] = [data(ia), data(ib)];
      let pixels = 0, max = 0;
      for (let i = 0; i < da.length; i += 4) {
        const d = Math.max(Math.abs(da[i] - db[i]), Math.abs(da[i + 1] - db[i + 1]), Math.abs(da[i + 2] - db[i + 2]), Math.abs(da[i + 3] - db[i + 3]));
        if (d) { pixels++; max = Math.max(max, d); }
      }
      return { pixels, max };
    }, [a.toString("base64"), b.toString("base64")]);
  } finally { await page.close(); }
}
const { server, origin } = await serve();
try {
  for (const [name, scenario] of Object.entries(scenarios)) {
    const device = name === "phone" ? { ...devices["iPhone 13"], colorScheme: "light" } : undefined;
    site.root = released;
    const before = await record(origin, scenario, device);
    site.root = current;
    const after = await record(origin, scenario, device);
    for (const e of after.errors) problems.push(`${name}: ${e}`);
    if (after.external.length) problems.push(`${name}: requests to other hosts: ${[...new Set(after.external)].join(", ")}`);
    if (before.points.length !== after.points.length) { problems.push(`${name}: ${before.points.length} checkpoints before, ${after.points.length} now`); continue; }
    for (const [i, p] of before.points.entries()) {
      const q = after.points[i];
      const where = `${name} / ${p.name}`;
      compared++;
      const file = (ext) => { mkdirSync(out, { recursive: true }); return join(out, `${where.replace(/\W+/g, "-")}.${ext}`); };
      if (p.storage !== q.storage) problems.push(`${where}: the saved game or stats differ`);
      if (expected.has(where)) {
        expected.delete(where);
        const what = [p.html !== q.html && "HTML", p.state !== q.state && "test hooks", !p.png.equals(q.png) && "screenshot"].filter(Boolean);
        changed.push(`${where} (${what.join(", ") || "nothing"})`);
        if (p.html !== q.html) { writeFileSync(file("before.html"), p.html); writeFileSync(file("now.html"), q.html); }
        if (!p.png.equals(q.png)) { writeFileSync(file("before.png"), p.png); writeFileSync(file("now.png"), q.png); }
        continue;
      }
      if (p.html !== q.html) {
        problems.push(`${where}: the page's HTML differs`);
        mkdirSync(out, { recursive: true });
        writeFileSync(join(out, `${where.replace(/\W+/g, "-")}.before.html`), p.html);
        writeFileSync(join(out, `${where.replace(/\W+/g, "-")}.now.html`), q.html);
      }
      if (p.state !== q.state) problems.push(`${where}: the game or the page's test hooks differ`);
      if (!p.png.equals(q.png)) {
        const d = await pixelDiff(p.png, q.png);
        if (d.pixels >= 0 && d.pixels <= ROUNDING.pixels && d.max <= ROUNDING.max) rounding.push(`${where} (${d.pixels} pixels, by up to ${d.max})`);
        else {
          problems.push(`${where}: the screenshots differ (${d.pixels < 0 ? "in size" : `${d.pixels} pixels, by up to ${d.max}`})`);
          mkdirSync(out, { recursive: true });
          writeFileSync(join(out, `${where.replace(/\W+/g, "-")}.before.png`), p.png);
          writeFileSync(join(out, `${where.replace(/\W+/g, "-")}.now.png`), q.png);
        }
      }
    }
  }
  for (const where of expected) problems.push(`--expect ${where}: no such checkpoint`);
} catch (e) {
  problems.push(`test crashed: ${e.stack ?? e}`);
} finally {
  await browser.close();
  server.close();
}

if (problems.length) {
  console.error(`same-as-release test FAILED against ${tag} (${problems.length}); files in ${out}:\n- ` + problems.join("\n- "));
  process.exit(1);
}
console.log(`same as ${tag}: ${compared - changed.length} of ${compared} checkpoints with identical screenshots, HTML, saved games and stats`
  + (rounding.length ? `; anti-aliasing rounding only in ${rounding.join(", ")}` : "")
  + (changed.length ? `; changed on purpose (--expect): ${changed.join(", ")}, files in ${out}` : ""));
