// Plays the play page (dist/play, built by scripts/build-play.mjs) in headless Chromium, as a person
// would: rolls, buys, ends turns, proposes a trade that a bot turns down (in its own words, with the
// numbers behind a toggle), reloads the page (the game and the bots' reasons must come back), skips to
// its turn, plays the game to the end (end screen, share text, stats), then starts a free game from the
// setup dialog and opens a daily challenge and a shared game by their links. Fails on console or page
// errors and on anything missing from the page.
//
//   node test/play-page.mjs [--screenshots <dir>] [--seed N]
import { createServer } from "node:http";
import { mkdirSync, readFileSync } from "node:fs";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const args = process.argv.slice(2);
const opt = (name) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : undefined; };
const shots = opt("--screenshots") ? resolve(opt("--screenshots")) : null;
const seed = Number(opt("--seed") ?? 20261217);
const root = resolve(fileURLToPath(new URL("../dist/play", import.meta.url)));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".bin": "application/octet-stream" };

const server = createServer((req, res) => {
  const url = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const path = normalize(join(root, url === "/" ? "index.html" : url));
  if (!path.startsWith(root)) { res.writeHead(403).end(); return; }
  try { res.writeHead(200, { "content-type": TYPES[extname(path)] || "application/octet-stream" }).end(readFileSync(path)); }
  catch { res.writeHead(404).end(); }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const origin = `http://127.0.0.1:${server.address().port}`;

const problems = [];
const check = (ok, what) => { if (!ok) problems.push(what); };
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, colorScheme: "light" });
page.on("pageerror", (e) => problems.push(`page error: ${e}`));
page.on("console", (m) => { if (m.type() === "error") problems.push(`console error: ${m.text()}`); });
page.on("response", (r) => { if (r.status() >= 400) problems.push(`HTTP ${r.status()} ${r.url()}`); });
if (shots) mkdirSync(shots, { recursive: true });
const shot = async (name) => { if (shots) await page.screenshot({ path: join(shots, name) }); };

const play = () => page.evaluate(() => {
  const p = window.__play;
  const s = p.game.state;
  return { round: s.round, phase: s.phase, waiting: p.game.waiting, over: p.game.over, seed: p.game.seed, moves: p.game.moves.length,
    roll: p.waitingForRoll, timeline: p.timeline.length, outcome: p.outcome && { verdict: p.outcome.verdict, by: p.outcome.by } };
});
const setSpeed = (v) => page.selectOption("#speed", v);
/** Click the first enabled button in the move panel whose text matches. */
const click = async (re) => {
  const b = page.locator("#actions button:enabled", { hasText: re }).first();
  if (await b.count()) { await b.click(); return true; }
  return false;
};
/** Answer whatever the page asks with a simple policy until `until` holds (or `max` clicks). */
async function autoplay(until, max = 3000) {
  for (let i = 0; i < max; i++) {
    const st = await play();
    if (await until(st)) return st;
    if (st.over) return st;
    if (!st.waiting && !st.roll) { await page.waitForTimeout(20); continue; }
    if (await click(/^Roll the dice|^Buy for|^Roll for doubles|^End turn|^Roll again|^Reject/)) continue;
    // raising funds: the first offered sale or mortgage
    if (await click(/^Mortgage|^Sell a building/)) continue;
    await page.waitForTimeout(20);
  }
  throw new Error("autoplay did not reach its goal");
}

try {
  await page.goto(`${origin}/?seed=${seed}`);
  await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  let st = await play();
  check(st.seed === seed, `started seed ${st.seed}, not ${seed}`);
  check(await page.locator(".cell").count() === 40, "the board does not have 40 squares");
  check(await page.locator("#players .player").count() === 4, "not four players");

  // A few rounds at full speed, buying everything.
  await setSpeed("instant");
  st = await autoplay((x) => x.round >= 6 && x.waiting && x.phase === 2);
  await page.waitForFunction(() => window.__play.timeline.length >= 3, null, { timeout: 60_000 });
  check(await page.locator("#chart svg path.series").count() === 4, "the win-probability chart does not show four lines");
  await setSpeed("normal");
  await shot("1-turn.png");

  // Propose trades until an opponent turns one down: ask a bot for a square that completes nothing for me.
  let declined = null;
  for (let tries = 0; tries < 12 && !declined; tries++) {
    st = await play();
    if (st.over) break;
    const target = await page.evaluate(() => {
      const { game, board } = window.__play, s = game.state;
      const sameGroup = (pos) => board.filter((sp) => sp.group === board[pos].group).map((sp) => sp.index);
      for (const opp of [2, 3, 1]) {
        if (s.players[opp].bankrupt) continue;
        for (let pos = 0; pos < 40; pos++) {
          const group = sameGroup(pos);
          if (s.owner[pos] !== opp || group.some((q) => s.owner[q] === game.human || s.houses[q] > 0)) continue;
          return { opp, pos }; // a square that completes nothing for me
        }
      }
      return null;
    });
    if (target && await click(/^Propose a trade/)) {
      check(await page.locator("#composer").isVisible(), "the trade composer did not open");
      await page.selectOption("#composer-partner", String(target.opp));
      check(await page.locator("#composer-send").isDisabled(), "an empty offer can be sent");
      check((await page.locator("#composer-preview .problem").textContent())?.includes("empty"), "no explanation for an empty offer");
      await page.locator(`#composer-get input[value="${target.pos}"]`).check();
      await page.fill("#composer-cash", "20");
      await page.locator("#composer-cash").dispatchEvent("input");
      check(await page.locator("#composer-send").isEnabled(), "a valid offer cannot be sent");
      if (tries === 0) await shot("2-trade-composer.png");
      await page.click("#composer-send");
      await page.waitForFunction(() => window.__play.outcome !== null || !window.__play.game.waiting, null, { timeout: 10_000 });
      await page.waitForFunction(() => window.__play.outcome !== null, null, { timeout: 30_000 });
      st = await play();
      if (st.outcome.verdict === "declined") {
        declined = st.outcome;
        check(await page.locator("#trade-card .reason .voice-line").count() > 0, "a declined offer shows no bot voice");
        check(await page.locator("#trade-card details.numbers").count() > 0, "a declined offer has no details toggle");
        await page.waitForFunction(() => window.__play.game.waiting, null, { timeout: 30_000 });
        await shot("3-declined-offer.png");
        await page.locator("#trade-card details.numbers summary").click();
        check(/By its valuation/.test(await page.locator("#trade-card details.numbers p").textContent()), "the details do not give the numbers");
        await shot("4-declined-offer-details.png");
        break;
      }
      if (st.outcome.verdict === "countered") await click(/^Reject/);
    }
    await setSpeed("instant");
    st = await autoplay((x) => x.waiting && x.phase === 2 && x.moves > st.moves + 2);
    await setSpeed("normal");
  }
  check(declined !== null, "no opponent declined an offer in 12 tries");

  // Reload: the same game comes back at the same point, the bots' reasons included.
  const before = await play();
  const reasonsBefore = await page.evaluate(() => window.__play.lines.filter((l) => l.reason).map((l) => l.text));
  await page.reload();
  await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  const after = await play();
  check(after.seed === before.seed && after.moves === before.moves && after.round === before.round, "reloading lost the game");
  check((await page.locator("#panel-log").textContent()).includes("Game restored"), "the log does not say the game was restored");
  const reasonsAfter = await page.evaluate(() => window.__play.lines.filter((l) => l.reason).map((l) => l.text));
  check(reasonsAfter.length > 0 && JSON.stringify(reasonsAfter) === JSON.stringify(reasonsBefore), "the opponents' reasons did not come back after a reload");
  check(await page.locator("#panel-log .note.voice details.numbers").count() > 0, "the log has no bot voices after a reload");

  // Skip to my turn, then play to the end.
  await click(/^End turn|^Roll again/);
  await page.click("#btn-skip");
  await page.waitForFunction(() => window.__play.game.waiting || window.__play.waitingForRoll || window.__play.game.over, null, { timeout: 30_000 });
  await setSpeed("instant");
  st = await autoplay(() => false, 20000);
  check(st.over, "the game did not finish");

  // The end screen: standings, share text with a link to this game, stats.
  await page.waitForSelector("#end[open]", { timeout: 10_000 });
  check(await page.locator("#end-table tbody tr").count() === 4, "the end screen does not list four players");
  const share = await page.inputValue("#share-text");
  check(/^(I beat Handel's RL agent|.* beat me) (in|on net worth after) \d+ rounds\n/.test(share), `unexpected share text: ${share}`);
  check(share.includes(`?seed=${seed}&seats=you,rl,heuristic,heuristic`), "the share link does not open this game");
  const games = () => page.evaluate(() => Object.values(window.__play.stats.tables).reduce((n, r) => n + r.games, 0));
  check(await games() === 1, "the finished game is not in the stats");
  await shot("5-end-screen.png");
  await page.click("#end button[value=close]");
  check(await page.locator("#actions button", { hasText: "See the results" }).count() === 1, "no way back to the results");
  await page.reload();
  await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  check(await games() === 1, "reloading a finished game counted it again");
  check(!(await page.locator("#end").evaluate((d) => d.open)), "the end screen reopened on reload");

  // New game: free play at a table of three, from the setup dialog.
  await page.click("#btn-new");
  await page.check('input[name="mode"][value="free"]');
  check((await page.locator("#stats-body").textContent()).includes("RL agent + 2 × heuristic"), "the stats are not in the setup dialog");
  await page.locator("#seat-list li", { hasText: "Heuristic" }).last().getByRole("button", { name: "Remove" }).click();
  await page.locator("#seat-list select").nth(0).selectOption("heuristic_notrade");
  await page.locator("#seat-list select").nth(1).selectOption("random");
  await page.fill("#seed-input", "42");
  await page.locator("#seed-input").dispatchEvent("input");
  await page.click("#setup-start");
  await page.waitForFunction(() => window.__play.game.seed === 42, null, { timeout: 10_000 });
  check(await page.locator("#players .player").count() === 3, "the free game does not have three players");
  check(/Free play · game 42/.test(await page.textContent("#meta-line")), "the header does not show the free game");

  // Links: a daily challenge, and a shared game with its own table.
  const fresh = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  fresh.on("pageerror", (e) => problems.push(`page error: ${e}`));
  await fresh.goto(`${origin}/?daily=1`);
  await fresh.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  const daily = await fresh.evaluate(() => ({ daily: window.__play.daily, kinds: window.__play.game.seats.map((x) => x.kind) }));
  check(daily.daily === 1 && daily.kinds.join() === "human,rl,heuristic,heuristic", `?daily=1 opened ${JSON.stringify(daily)}`);
  check(/^Daily #1/.test(await fresh.textContent("#meta-line")), "the header does not name the daily challenge");
  const fresh2 = await browser.newPage();
  await fresh2.goto(`${origin}/?seed=5&seats=random,you,always_buy`);
  await fresh2.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  const linked = await fresh2.evaluate(() => ({ seed: window.__play.game.seed, human: window.__play.game.human, n: window.__play.game.seats.length }));
  check(linked.seed === 5 && linked.human === 1 && linked.n === 3, `the shared link opened ${JSON.stringify(linked)}`);
} catch (e) {
  problems.push(`test crashed: ${e.stack ?? e}`);
} finally {
  await browser.close();
  server.close();
}

if (problems.length) {
  console.error(`play page test FAILED (${problems.length}):\n- ` + problems.join("\n- "));
  process.exit(1);
}
console.log(`play page test passed (seed ${seed})` + (shots ? `; screenshots in ${shots}` : ""));
