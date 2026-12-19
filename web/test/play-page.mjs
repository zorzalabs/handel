// Plays the play page (dist/play, built by scripts/build-play.mjs) in headless Chromium, as a person
// would: rolls, buys, ends turns, proposes a trade that a bot turns down (in its own words, with the
// numbers behind a toggle), reloads the page (the game and the bots' reasons must come back), skips to
// its turn, plays the game to the end (end screen, share text, stats), then starts a free game from the
// setup dialog and opens a daily challenge and a shared game by their links. Then it plays a whole
// game again on a phone-sized touch screen. Fails on console or page errors and on anything missing
// from the page. The LLM opponents' code (llm.js) is loaded only when the setup dialog opens (or for a
// link with an LLM seat): until then nothing of them shows. The setup dialog offers them in free play
// only, with a line about the OpenRouter key. Without LLM seats the page requests nothing from another host.
//
//   node test/play-page.mjs [--screenshots <dir>] [--seed N]
import { createServer } from "node:http";
import { mkdirSync, readFileSync } from "node:fs";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, devices } from "playwright";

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
/** Every request to another host, from every page of the test. */
const external = [];
let llmScripts = 0;
const watch = (p) => p.on("request", (r) => {
  if (!r.url().startsWith(origin)) external.push(r.url());
  if (new URL(r.url()).pathname.endsWith("/llm.js")) llmScripts++;
});
watch(page);
/** Before the setup dialog opens (and in games without them), the LLM opponents leave no trace. */
const LLM_PARTS = "#llm-bar, #llm-fields, #llm-key-dialog, #llm-setup-slot, #composer-message-row, .llm-cost, .ev-talk, .note.llm, .model-id";
async function noLLM(p, where) {
  const found = await p.evaluate((sel) => ({
    parts: [...document.querySelectorAll(sel)].map((e) => e.id || e.className),
    options: [...document.querySelectorAll("#seat-list option")].filter((o) => /llm|LLM|OpenRouter/.test(o.value + o.textContent)).length,
    api: window.__play && "llm" in window.__play,
    text: /OpenRouter|LLM/.test(document.body.innerText),
    stored: Object.keys(localStorage).filter((k) => /openrouter|llm/i.test(k)),
  }), LLM_PARTS);
  check(found.parts.length === 0, `${where}: LLM elements on the normal page: ${found.parts.join(", ")}`);
  check(found.options === 0, `${where}: LLM seats offered on the normal page`);
  check(!found.api, `${where}: the page exposes LLM state`);
  check(!found.text, `${where}: the page mentions LLMs or OpenRouter`);
  check(found.stored.length === 0, `${where}: LLM settings stored: ${found.stored.join(", ")}`);
}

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

/**
 * A counter-offer, turned down: the offer card must then say "You turned down …'s counter-offer", also after a
 * reload. At a table of bots only, the test asks a copy of the game (in the page) which offer a bot would
 * counter, then makes that offer through the page.
 */
async function counterGame() {
  const cp = await browser.newPage({ viewport: { width: 1440, height: 900 }, colorScheme: "light" });
  cp.on("pageerror", (e) => problems.push(`counter game: page error: ${e}`));
  cp.on("console", (m) => { if (m.type() === "error") problems.push(`counter game: console error: ${m.text()}`); });
  watch(cp);
  await cp.goto(`${origin}/?seed=1&seats=you,heuristic,heuristic`); // a bot counters early in this game
  await cp.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  await cp.click("#intro-ok");
  await cp.selectOption("#speed", "instant");
  const state = () => cp.evaluate(() => ({ waiting: window.__play.game.waiting, phase: window.__play.game.state.phase, over: window.__play.game.over,
    roll: window.__play.waitingForRoll, moves: window.__play.game.moves.length }));
  const press = async (re) => {
    const b = cp.locator("#actions button:enabled", { hasText: re }).first();
    if (await b.count()) { await b.click(); return true; }
    return false;
  };
  let found = null;
  for (let turn = 0; turn < 80 && !found; turn++) {
    // play on to my next turn's trading moment
    const from = (await state()).moves;
    for (let i = 0; i < 2000; i++) {
      const st = await state();
      if (st.over || (st.waiting && st.phase === 2 && st.moves > from)) break;
      if (!st.waiting && !st.roll) { await cp.waitForTimeout(10); continue; }
      if (await press(/^Roll the dice|^Buy for|^Roll for doubles|^End turn|^Roll again|^Reject|^Mortgage|^Sell a building/)) continue;
      await cp.waitForTimeout(10);
    }
    if ((await state()).over) break;
    found = await cp.evaluate(() => {
      const g = window.__play.game, s = g.state;
      for (let opp = 0; opp < g.seats.length; opp++) {
        if (opp === g.human || s.players[opp].bankrupt) continue;
        for (let pos = 0; pos < 40; pos++) {
          if (s.owner[pos] !== opp || s.houses[pos] > 0) continue;
          for (const cash of [20, 60, 120]) {
            const a = { type: "ProposeTrade", offer: { proposer: g.human, responder: opp, give_props: [], take_props: [pos], give_cash: cash, take_cash: 0, message: "", promises: [] } };
            if (g.check(a)) continue;
            const copy = g.constructor.restore(g.save([]), null);
            copy.play(a);
            let step;
            do { step = copy.stepAuto(); } while (step.player !== opp && !copy.waiting && !copy.over);
            if (step.player === opp && step.action.type === "CounterTrade") return { opp, pos, cash };
          }
        }
      }
      return null;
    });
  }
  check(found !== null, "counter game: no offer that a bot would counter in 80 turns");
  if (!found) { await cp.close(); return; }
  await press(/^Propose a trade/);
  await cp.selectOption("#composer-partner", String(found.opp));
  await cp.locator(`#composer-get input[value="${found.pos}"]`).check();
  await cp.fill("#composer-cash", String(found.cash));
  await cp.locator("#composer-cash").dispatchEvent("input");
  await cp.selectOption("#speed", "normal");
  await cp.click("#composer-send");
  await cp.waitForFunction(() => window.__play.outcome?.verdict === "countered" && window.__play.game.waiting, null, { timeout: 30_000 });
  check(/countered your offer/.test(await cp.textContent("#trade-card")), "counter game: the offer card does not show the counter-offer");
  await press(/^Reject/);
  const card = async () => cp.textContent("#trade-card");
  check(/You turned down Heuristic \d's counter-offer/.test(await card()) && !/countered your offer/.test(await card()), `counter game: the offer card after turning down the counter-offer: ${await card()}`);
  if (shots) await cp.screenshot({ path: join(shots, "4b-turned-down-counter.png") });
  await cp.reload();
  await cp.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  check(/You turned down Heuristic \d's counter-offer/.test(await card()), `counter game: the offer card after a reload: ${await card()}`);
  await cp.close();
}

/** A whole game on a phone (390 x 844, touch), tapping as a person would; nothing may be wider than the screen. */
async function phoneGame() {
  const ctx = await browser.newContext({ ...devices["iPhone 13"], colorScheme: "light" });
  const ph = await ctx.newPage();
  watch(ph);
  ph.on("pageerror", (e) => problems.push(`phone: page error: ${e}`));
  ph.on("console", (m) => { if (m.type() === "error") problems.push(`phone: console error: ${m.text()}`); });
  const pshot = async (name) => { if (shots) await ph.screenshot({ path: join(shots, name) }); };
  const fits = async (where) => {
    const w = await ph.evaluate(() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]);
    check(w[0] <= w[1], `phone: the page is wider than the screen (${w[0]} > ${w[1]}) ${where}`);
  };
  const state = () => ph.evaluate(() => { const p = window.__play, s = p.game.state;
    return { round: s.round, phase: s.phase, waiting: p.game.waiting, over: p.game.over, roll: p.waitingForRoll, outcome: p.outcome?.verdict ?? null }; });
  const tap = async (re) => {
    const b = ph.locator("#actions button:enabled", { hasText: re }).first();
    if (await b.count()) { await b.tap(); return true; }
    return false;
  };
  await ph.goto(`${origin}/?seed=${seed + 1}`);
  await ph.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  await ph.locator("#intro-ok").tap();
  await fits("at the start");
  for (const id of ["#btn-skip", "#speed", "#btn-new", "#btn-help"]) {
    const box = await ph.locator(id).boundingBox();
    check(box && box.x >= 0 && box.x + box.width <= 390 && box.width >= 40, `phone: ${id} does not fit the header`);
  }
  await ph.locator(".cell").nth(1).tap();
  check(/Lelystad|Radom|\w/.test(await ph.textContent("#cell-info")) && await ph.locator("#cell-info").isVisible(), "phone: tapping a square shows nothing");
  await ph.selectOption("#speed", "instant");
  let traded = false, st;
  for (let i = 0; i < 20000; i++) {
    st = await state();
    if (st.over) break;
    if (!st.waiting && !st.roll) { await ph.waitForTimeout(15); continue; }
    if (!traded && st.waiting && st.phase === 2 && st.round >= 4 && await ph.locator("#actions button", { hasText: /^Propose a trade/ }).count()) {
      // one trade through the composer, by touch
      await tap(/^Propose a trade/);
      const opp = await ph.evaluate(() => { const s = window.__play.game.state;
        return [2, 3, 1].find((p) => !s.players[p].bankrupt && s.owner.some((o, k) => o === p && !s.houses[k])); });
      await ph.selectOption("#composer-partner", String(opp));
      await ph.locator("#composer-get input:enabled").first().tap();
      await ph.fill("#composer-cash", "30");
      await ph.locator("#composer-cash").dispatchEvent("input");
      await fits("with the composer open");
      await pshot("phone-2-composer.png");
      await ph.locator("#composer-send").tap();
      await ph.waitForFunction(() => window.__play.outcome !== null, null, { timeout: 30_000 });
      traded = true;
      await ph.selectOption("#speed", "normal");
      await ph.waitForFunction(() => window.__play.game.waiting || window.__play.game.over, null, { timeout: 30_000 });
      await pshot("phone-1-turn.png");
      await fits("after a trade");
      await ph.selectOption("#speed", "instant");
      continue;
    }
    if (await tap(/^Roll the dice|^Buy for|^Roll for doubles|^End turn|^Roll again|^Reject/)) continue;
    if (await tap(/^Mortgage|^Sell a building/)) continue;
    await ph.waitForTimeout(15);
  }
  check(traded, "phone: no trade was made");
  check(st.over, "phone: the game did not finish");
  await ph.waitForSelector("#end[open]", { timeout: 10_000 });
  await fits("on the end screen");
  await pshot("phone-3-end-screen.png");
  for (const v of ["close", "again", "new"]) {
    const b = ph.locator(`#end button[value=${v}]`);
    await b.scrollIntoViewIfNeeded();
    const box = await b.boundingBox();
    check(box && box.x >= 0 && box.x + box.width <= 390, `phone: the end screen's ${v} button is off screen`);
  }
  await ph.locator("#end button[value=new]").tap();
  await ph.waitForSelector("#setup[open]");
  await ph.locator('input[name="mode"][value="free"]').tap();
  await fits("in the setup dialog");
  await pshot("phone-4-setup.png");
  await ph.locator("#setup-start").scrollIntoViewIfNeeded();
  check(await ph.locator("#setup-start").isVisible(), "phone: Start cannot be reached in the setup dialog");
  await ctx.close();
}

try {
  await page.goto(`${origin}/?seed=${seed}`);
  await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  // The intro opens on the first visit, holds the game, and does not come back once closed.
  await page.waitForSelector("#intro[open]", { timeout: 5_000 });
  const ib = await page.locator("#intro").boundingBox();
  check(ib && Math.abs(ib.x + ib.width / 2 - 720) < 20 && ib.y > 20, "the intro is not centred on the screen");
  await shot("0-intro.png");
  check((await play()).moves === 0, "the game went on behind the intro");
  await noLLM(page, "intro");
  await page.click("#intro-ok");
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
      if (tries === 0) { await shot("2-trade-composer.png"); await noLLM(page, "trade composer"); }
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
  check(!(await page.locator("#intro").evaluate((d) => d.open)), "the intro came back after a reload");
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
  await noLLM(page, "end screen");
  await page.click("#end button[value=close]");
  check(await page.locator("#actions button", { hasText: "See the results" }).count() === 1, "no way back to the results");
  await page.reload();
  await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  check(await games() === 1, "reloading a finished game counted it again");
  check(!(await page.locator("#end").evaluate((d) => d.open)), "the end screen reopened on reload");

  // New game: free play at a table of three, from the setup dialog.
  await page.click("#btn-new");
  await page.check('input[name="mode"][value="free"]');
  check(llmScripts === 1, `opening the setup dialog loaded llm.js ${llmScripts} times, not once`);
  const setup = await page.evaluate(() => ({
    options: [...document.querySelectorAll("#seat-list select")[0].options].map((o) => o.textContent),
    hint: document.getElementById("llm-hint")?.checkVisibility() ? document.getElementById("llm-hint").textContent : "",
    fields: !!document.getElementById("llm-fields")?.checkVisibility(),
  }));
  check(["Claude Haiku 5.5 (LLM, your key)", "Claude Sonnet 5.5 (LLM, your key)", "Claude Opus 5.5 (LLM, your key)", "Other OpenRouter model…"]
    .every((o) => setup.options.includes(o)), `the setup dialog does not offer the LLM seats: ${setup.options.join(" | ")}`);
  check(/need your own OpenRouter API key/.test(setup.hint), "free play has no line about the OpenRouter key");
  check(!setup.fields, "the key fields show although no seat is an LLM");
  await shot("6-setup-with-llm-seats.png");
  await page.check('input[name="mode"][value="daily"]');
  check(!(await page.locator("#llm-hint").isVisible()) && !(await page.locator("#llm-fields").isVisible()), "the daily challenge shows the LLM key line");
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
  const noTrace = await page.evaluate(() => ({ bar: !!document.getElementById("llm-bar"), notes: document.querySelectorAll(".note.llm, .llm-cost").length,
    message: !!document.getElementById("composer-message-row")?.checkVisibility(), dialog: !!document.getElementById("llm-key-dialog")?.open }));
  check(!noTrace.bar && !noTrace.notes && !noTrace.message && !noTrace.dialog, `a game without LLM seats shows LLM parts: ${JSON.stringify(noTrace)}`);

  // Links: a daily challenge, and a shared game with its own table.
  const fresh = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  fresh.on("pageerror", (e) => problems.push(`page error: ${e}`));
  watch(fresh);
  await fresh.goto(`${origin}/?daily=1`);
  await fresh.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  const daily = await fresh.evaluate(() => ({ daily: window.__play.daily, kinds: window.__play.game.seats.map((x) => x.kind) }));
  check(daily.daily === 1 && daily.kinds.join() === "human,rl,heuristic,heuristic", `?daily=1 opened ${JSON.stringify(daily)}`);
  check(/^Daily #1/.test(await fresh.textContent("#meta-line")), "the header does not name the daily challenge");
  const fresh2 = await browser.newPage();
  watch(fresh2);
  await fresh2.goto(`${origin}/?seed=5&seats=random,you,always_buy`);
  await fresh2.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  const linked = await fresh2.evaluate(() => ({ seed: window.__play.game.seed, human: window.__play.game.human, n: window.__play.game.seats.length }));
  check(linked.seed === 5 && linked.human === 1 && linked.n === 3, `the shared link opened ${JSON.stringify(linked)}`);
  await noLLM(fresh, "daily challenge by link");
  await noLLM(fresh2, "shared link");
  // A link to an LLM game opens it and asks for the player's key; nothing is sent anywhere without one.
  const fresh3 = await browser.newPage();
  watch(fresh3);
  await fresh3.goto(`${origin}/?seed=6&seats=you,llm:anthropic/claude-haiku-5.5,heuristic`);
  await fresh3.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  const kinds = await fresh3.evaluate(() => window.__play.game.seats.map((x) => x.kind).join());
  check(kinds === "human,llm,heuristic", `a link with an LLM seat opened ${kinds}`);
  check(await fresh3.locator("#llm-key-dialog").evaluate((d) => d.open), "a link with an LLM seat does not ask for the key");

  await counterGame();
  await phoneGame();
  check(external.length === 0, `requests to other hosts: ${[...new Set(external)].join(", ")}`);
  check(llmScripts === 3, `llm.js was loaded ${llmScripts} times, not 3 (the setup dialog on desktop and on the phone, the LLM link)`);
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
