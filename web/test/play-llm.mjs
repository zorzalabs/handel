// The play page's LLM opponents, in headless Chromium, with OpenRouter
// mocked: no request leaves this machine and no real key is used. A person seats "Claude Haiku 5.5" next to
// the RL agent and a heuristic bot, enters a (fake) key, plays, haggles with the model (a counteroffer with
// a message, accepted), answers the model's own offer, and sees its reasoning and messages in the log. Calls
// that fail let the heuristic bot decide and the log says so; a refused key stops the calls until a new key
// is entered, and a management key is named as such; the running cost is shown. The key must never appear in any request except in the
// Authorization header of requests to openrouter.ai, never in a URL, never in localStorage or
// sessionStorage (a key an earlier version stored is removed), and never in the saved game. The LLM code
// (llm.js) is loaded only when the setup dialog opens (or for a game with LLM seats). Daily challenges stay
// LLM-free.
//
//   node test/play-llm.mjs [--screenshots <dir>]
import { createServer } from "node:http";
import { mkdirSync, readFileSync } from "node:fs";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const args = process.argv.slice(2);
const shots = args.includes("--screenshots") ? resolve(args[args.indexOf("--screenshots") + 1]) : null;
const root = resolve(fileURLToPath(new URL("../dist/play", import.meta.url)));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".bin": "application/octet-stream" };
const KEY = "sk-or-v1-handel-test-0000-not-a-real-key-7f3a";
const KEY2 = "sk-or-v1-handel-test-1111-second-fake-key-9c2e";
const MGMT_KEY = "sk-or-v1-handel-test-3333-fake-management-key-0a6f"; // the mock treats it as a management key
const SEED = 4242;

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
if (shots) mkdirSync(shots, { recursive: true });

// --- the mocked OpenRouter ------------------------------------------------------------------------------
// It answers like a careful player would, from the prompt alone, in the reply format the prompt asks for.
const mock = {
  calls: 0, keyInfos: 0, bodies: [], failNext: 0, refuseNext: 0,
  counter: null, // { give: name, cash } : counter the human's next offer with these terms
  proposeToHuman: false, // propose a trade to P0 at the next turn where one may be proposed
};
function mockReply(body) {
  const prompt = body.messages.find((m) => m.role === "user").content;
  const kind = /^DECISION: (\w+)$/m.exec(prompt)[1];
  const opts = JSON.parse(/^OPTIONS: (.*)$/m.exec(prompt)[1]);
  const has = (a) => opts.some((o) => o.action === a);
  if (kind === "buy") return has("buy") ? { action: "buy", reasoning: "It is cheap for what it can earn, and I keep a cash cushion." }
    : { action: "decline", reasoning: "I cannot afford it." };
  if (kind === "jail") return { action: has("pay_fine") ? "pay_fine" : "roll", reasoning: "Get out early while the board is still open." };
  if (kind === "raise_funds") return { actions: opts, reasoning: "Mortgage the least useful squares first." };
  if (kind === "manage") {
    const humanProps = [...prompt.matchAll(/([^|:\n]+?) \(#(\d+)\): P0,/g)].map((m) => m[1].trim());
    if (mock.proposeToHuman && /You may also propose ONE trade/.test(prompt) && humanProps.length) {
      mock.proposeToHuman = false;
      return { actions: [], trade: { to: "P0", give: { properties: [], cash: 150 }, receive: { properties: [humanProps[0]], cash: 0 },
        message: `150 fl for ${humanProps[0]}: cash you can use right away.`, promises: ["I will not build on that group for 5 rounds"] },
      reasoning: `${humanProps[0]} brings me closer to a set; 150 fl is a fair price.` };
    }
    return { actions: [], trade: null, reasoning: "Nothing worth doing this turn; I hold my cash for rent." };
  }
  // respond
  if (/with P0:/.test(prompt) && mock.counter && has("counter")) {
    const c = mock.counter;
    mock.counter = null;
    return { action: "counter", message: `${c.give} is worth more than that to me. ${c.cash} fl and it's yours.`,
      counter: { give: { properties: [c.give], cash: 0 }, receive: { properties: [], cash: c.cash } },
      reasoning: `20 fl is far below ${c.give}'s value; ${c.cash} fl covers the rent it would have earned me.` };
  }
  if (/with P0:/.test(prompt) && has("accept")) return { action: "accept", message: "Deal.", reasoning: "That is close enough to its value." };
  return { action: "reject", message: "Not for me, thanks.", reasoning: "This helps them more than me." };
}

const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, colorScheme: "light" });
const requests = [];
context.on("request", (r) => requests.push(r));
const CORS = { "access-control-allow-origin": "*" };
await context.route(/^https:\/\/openrouter\.ai\//, async (route) => {
  const req = route.request();
  const auth = (await req.allHeaders()).authorization ?? "";
  if (new URL(req.url()).pathname === "/api/v1/key") { // OpenRouter's description of the key
    mock.keyInfos++;
    await route.fulfill({ status: 200, contentType: "application/json", headers: CORS,
      body: JSON.stringify({ data: { label: "test", limit: 5, is_free_tier: false, is_management_key: auth.includes(MGMT_KEY) } }) });
    return;
  }
  mock.calls++;
  if (mock.failNext > 0) { mock.failNext--; await route.abort("failed"); return; }
  const refuse = (message) => route.fulfill({ status: 401, contentType: "application/json", headers: CORS, body: JSON.stringify({ error: { message, code: 401 } }) });
  if (auth.includes(MGMT_KEY)) { await refuse("User not found."); return; } // what OpenRouter answers a management key
  if (mock.refuseNext > 0) { mock.refuseNext--; await refuse("Invalid API key"); return; }
  const body = JSON.parse(req.postData());
  mock.bodies.push(body);
  const content = JSON.stringify(mockReply(body));
  await new Promise((r) => setTimeout(r, 30));
  await route.fulfill({ status: 200, contentType: "application/json", headers: { "access-control-allow-origin": "*" },
    body: JSON.stringify({ id: `gen-${mock.calls}`, model: body.model, choices: [{ message: { role: "assistant", content } }],
      usage: { prompt_tokens: 3200, completion_tokens: 180, cost: 0.00041, prompt_tokens_details: { cached_tokens: 2400 } } }) });
});

const page = await context.newPage();
page.on("pageerror", (e) => problems.push(`page error: ${e}`));
page.on("console", (m) => { if (m.type() === "error" && !/net::ERR_FAILED|Failed to load resource/.test(m.text())) problems.push(`console error: ${m.text()}`); });
const shot = async (name, loc) => { if (shots) await (loc ?? page).screenshot({ path: join(shots, name) }); };

const play = () => page.evaluate(() => {
  const p = window.__play, s = p.game.state;
  return { round: s.round, phase: s.phase, waiting: p.game.waiting, over: p.game.over, moves: p.game.moves.length, roll: p.waitingForRoll,
    seats: p.game.seats.map((x) => x.kind), llm: p.llm ?? null, from: s.trade?.proposer ?? -1, outcome: p.outcome && { verdict: p.outcome.verdict, by: p.outcome.by } };
});
const click = async (re) => {
  const b = page.locator("#actions button:enabled", { hasText: re }).first();
  if (await b.count()) { await b.click(); return true; }
  return false;
};
async function autoplay(until, max = 4000) {
  for (let i = 0; i < max; i++) {
    const st = await play();
    if (await until(st)) return st;
    if (st.over) return st;
    if (!st.waiting && !st.roll) { await page.waitForTimeout(20); continue; }
    if (await click(/^Roll the dice|^Buy for|^Roll for doubles|^End turn|^Roll again|^Reject/)) continue;
    if (await click(/^Mortgage|^Sell a building/)) continue;
    await page.waitForTimeout(20);
  }
  throw new Error("autoplay did not reach its goal");
}
/** Everything the page keeps in this browser: localStorage and sessionStorage. */
const storage = () => page.evaluate(() => ({
  ...Object.fromEntries(Object.keys(localStorage).map((k) => [k, localStorage.getItem(k)])),
  ...Object.fromEntries(Object.keys(sessionStorage).map((k) => ["session:" + k, sessionStorage.getItem(k)])),
}));
const keyStored = async () => Object.entries(await storage()).filter(([k, v]) => [KEY, KEY2, OLD_KEY].some((x) => v.includes(x) || k.includes(x))).map(([k]) => k);
const OLD_KEY = "sk-or-v1-handel-test-2222-stored-by-old-version-4d1b";
const llmScripts = () => requests.filter((r) => new URL(r.url()).pathname.endsWith("/llm.js")).length;

try {
  // A key that an earlier version stored ("remember on this device") is removed when the page loads.
  await page.goto(`${origin}/play.css`);
  await page.evaluate((k) => localStorage.setItem("handel-play/openrouter-key", k), OLD_KEY);
  await page.goto(`${origin}/`);
  await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  await page.click("#intro-ok");
  check((await keyStored()).length === 0, "the key an earlier version stored is still there");
  check(llmScripts() === 0 && (await play()).llm === null, "the LLM code was loaded before the setup dialog opened");

  // Setup: the LLM seats are offered in free play (not in the daily challenge), with a line about the key.
  await page.click("#btn-new");
  await page.waitForSelector("#setup[open]");
  check(llmScripts() === 1, "opening the setup dialog did not load llm.js once");
  await page.check('input[name="mode"][value="daily"]');
  check(!(await page.locator("#llm-hint").isVisible()) && !(await page.locator("#llm-fields").isVisible()), "the daily challenge shows the LLM key line or fields");
  await page.check('input[name="mode"][value="free"]');
  check(/own OpenRouter API key/.test(await page.locator("#llm-hint").textContent()) && await page.locator("#llm-hint").isVisible(), "free play has no line about the OpenRouter key");
  check(!(await page.locator("#llm-fields").isVisible()), "the key fields show without an LLM seat");
  const options = await page.locator("#seat-list select").first().locator("option").allTextContents();
  check(["Claude Haiku 5.5", "Claude Sonnet 5.5", "Claude Opus 5.5", "Other OpenRouter model"].every((m) => options.some((o) => o.startsWith(m))),
    `the seat choices lack the Claude models: ${options.join(" | ")}`);
  await page.locator("#seat-list select").nth(0).selectOption("llm:anthropic/claude-haiku-5.5");
  check(await page.locator("#llm-fields").isVisible(), "no key field once an LLM seat is picked");
  check(/OpenRouter key/.test(await page.textContent("#setup-problem")) && await page.locator("#setup-start").isDisabled(),
    "an LLM seat can be started without a key");
  check(/spending limit/.test(await page.textContent("#llm-fields")) && /only\s+to openrouter\.ai/.test(await page.textContent("#llm-fields")),
    "no note about the spending limit and where the key goes");
  // another model by its id, then back to Haiku
  await page.locator("#seat-list select").nth(2).selectOption("llm:other");
  await page.fill("#seat-list .model-id", "not a model");
  check(/model id/.test(await page.textContent("#setup-problem")), "a malformed model id is accepted");
  await page.locator("#seat-list select").nth(2).selectOption("heuristic");
  await page.locator("#seat-list select").nth(1).selectOption("rl");
  await page.fill("#llm-key", KEY);
  await page.fill("#seed-input", String(SEED));
  await page.locator("#seed-input").dispatchEvent("input");
  check(await page.locator("#setup-start").isEnabled(), `cannot start: ${await page.textContent("#setup-problem")}`);
  await shot("llm-1-setup.png", page.locator("#setup"));
  await page.click("#setup-start");
  await page.waitForFunction((seed) => window.__play.game.seed === seed, SEED, { timeout: 10_000 });
  let st = await play();
  check(st.seats.join() === "human,llm,rl,heuristic", `seats ${st.seats.join()}`);
  check(await page.locator("#llm-bar").isVisible(), "no LLM cost bar");
  check(/LLM · anthropic\/claude-haiku-5\.5/.test(await page.textContent("#player-1")), "the player card does not name the model");

  // Play until Claude owns a square we can ask for, watching it think and decide.
  await page.selectOption("#speed", "instant");
  st = await autoplay(async (x) => x.waiting && x.phase === 2 && x.round >= 3 && await page.evaluate(() => {
    const s = window.__play.game.state, b = window.__play.board;
    return s.owner.some((o, k) => o === 1 && !b.filter((q) => q.group === b[k].group).some((q) => s.houses[q.index] > 0 || s.owner[q.index] === 0));
  }));
  check(mock.calls > 3, `Claude was asked only ${mock.calls} times`);
  check((await page.locator("#panel-log .note.llm").count()) > 0, "no LLM reasoning in the log");
  check(/I keep a cash cushion|hold my cash/.test(await page.textContent("#panel-log")), "the model's reasoning is not in the log");
  const b0 = mock.bodies[0];
  check(b0.model === "anthropic/claude-haiku-5.5" && b0.max_tokens === 4000 && b0.reasoning?.effort === "low", `request settings ${JSON.stringify({ ...b0, messages: undefined })}`);
  check(Array.isArray(b0.messages[0].content) && b0.messages[0].content[0].cache_control?.type === "ephemeral"
    && /^You are playing HANDEL/.test(b0.messages[0].content[0].text), "the system prompt is not the benchmark's, cached");
  check(/^ROUND \d+ of 150\. You are P1\./.test(b0.messages[1].content) && /\nDECISION: \w+\n/.test(b0.messages[1].content), "the decision prompt is not the benchmark's");

  // Haggle: ask Claude for a square for 20 fl; it counters (with a message); accept.
  await page.selectOption("#speed", "normal");
  const target = await page.evaluate(() => {
    const s = window.__play.game.state, b = window.__play.board;
    const pos = s.owner.findIndex((o, k) => o === 1 && !b.filter((q) => q.group === b[k].group).some((q) => s.houses[q.index] > 0 || s.owner[q.index] === 0));
    return { pos, name: b[pos].name };
  });
  mock.counter = { give: target.name, cash: 140 };
  await click(/^Propose a trade/);
  await page.selectOption("#composer-partner", "1");
  check(await page.locator("#composer-message-row").isVisible(), "no message field when proposing to an LLM");
  await page.locator(`#composer-get input[value="${target.pos}"]`).check();
  await page.fill("#composer-cash", "20");
  await page.locator("#composer-cash").dispatchEvent("input");
  await page.fill("#composer-message", "20 fl for it? You don't have the rest of that set anyway.");
  await page.click("#composer-send");
  await page.waitForFunction(() => window.__play.outcome?.verdict === "countered" && window.__play.game.waiting, null, { timeout: 30_000 });
  const asked = mock.bodies[mock.bodies.length - 1].messages[1].content;
  check(asked.includes("DECISION: respond") && asked.includes(`Message from P0: "20 fl for it? You don't have the rest of that set anyway."`),
    "Claude did not get the human's message with the offer");
  check(/140 fl and it's yours/.test(await page.textContent("#actions")), "the counteroffer's message is not shown");
  await shot("llm-2-counteroffer.png");
  await click(/^Accept/);
  await page.waitForFunction((pos) => window.__play.game.state.owner[pos] === 0, target.pos, { timeout: 10_000 });
  const card = await page.textContent("#trade-card");
  check(/You accepted Claude Haiku 5\.5's counter-offer/.test(card) && !/countered your offer/.test(card), `the offer card after accepting the counter-offer: ${card}`);
  check(/140 fl cash/.test(card), "the offer card does not show the counter-offer's terms");
  await page.click("#tab-log");
  const log = await page.textContent("#panel-log");
  check(log.includes("You don't have the rest of that set anyway") && log.includes("140 fl and it's yours"), "the negotiation's messages are not in the log");
  check(/20 fl is far below/.test(log), "Claude's reasoning for the counteroffer is not in the log");
  await page.locator("#panel-log").evaluate((n) => { n.scrollTop = n.scrollHeight; });
  await shot("llm-3-trade-with-claude.png");

  // Claude proposes a trade to us (message and a promise); we reject it.
  mock.proposeToHuman = true;
  await page.selectOption("#speed", "instant");
  st = await autoplay(async (x) => x.waiting && x.phase === 4 && x.from === 1);
  check(/150 fl for/.test(await page.textContent("#actions")) && /I will not build on that group/.test(await page.textContent("#actions")),
    "Claude's offer to us does not show its message and promise");
  await shot("llm-4-offer-from-claude.png");
  await click(/^Reject/);

  // Failed calls: the heuristic bot decides, and the log says so.
  const infoBefore = await page.locator("#panel-log .note.llm.fallback").count();
  mock.failNext = 3; // the first attempt and both retries
  st = await autoplay(async () => mock.failNext === 0 && await page.locator("#panel-log .note.llm.fallback").count() > infoBefore);
  check(/call failed \(gave up after 3 attempts; last error: network error.*\): the heuristic bot made this decision/.test(await page.textContent("#panel-log")),
    "a failed call is not reported in the log");

  // A refused key: calls stop (once in the log, a warning in the bar, OpenRouter's message) until a new key is entered.
  mock.refuseNext = 1;
  st = await autoplay(async () => /LLM calls stopped: OpenRouter refused the key \(HTTP 401: Invalid API key\)/.test(await page.textContent("#llm-bar")));
  let callsWhenStopped = mock.calls;
  st = await autoplay(async (x) => x.round >= st.round + 2);
  check(mock.calls === callsWhenStopped, "calls went on after the key was refused");
  check((await page.textContent("#panel-log")).split("OpenRouter refused the key").length - 1 === 1, "the refused key is reported more than once in the log");
  check(mock.keyInfos === 1, `OpenRouter was asked about the refused key ${mock.keyInfos} times, not once`);

  // A management key: named as such, in the bar and next to the key field, instead of OpenRouter's "User not found."
  await page.click("#llm-bar button");
  await page.fill("#llm-key", MGMT_KEY);
  await page.click("#llm-key-ok");
  const MGMT = "This is a management key. Create a normal API key with a credit limit instead.";
  st = await autoplay(async () => (await page.textContent("#llm-bar")).includes(MGMT));
  check(!/User not found/.test(await page.textContent("#llm-bar")), "the bar shows OpenRouter's raw error for a management key");
  callsWhenStopped = mock.calls;
  await page.click("#llm-bar button");
  check((await page.textContent("#llm-key-problem")) === MGMT && await page.locator("#llm-key-problem").isVisible(), "the key field does not say it is a management key");
  await shot("llm-5-management-key.png");
  await page.fill("#llm-key", KEY2);
  check(!(await page.locator("#llm-key-problem").isVisible()), "the management key message stays after a new key is typed");
  await page.click("#llm-key-ok");
  st = await autoplay(async () => mock.calls > callsWhenStopped);
  check(!/LLM calls stopped/.test(await page.textContent("#llm-bar")), "calls did not resume with a new key");
  check(/LLM calls: \d+ · about \$0\.0\d+ so far · limit \$1\.00/.test(await page.textContent("#llm-bar")), `cost bar: ${await page.textContent("#llm-bar")}`);

  // Reload: the game comes back with Claude's decisions (not asked again); the key is gone and asked for again.
  const before = await page.evaluate(() => ({ moves: window.__play.game.moves.length, llm: window.__play.game.llmMoves.length, log: window.__play.game.state.log.length }));
  check((await keyStored()).length === 0, `the key is stored: ${await keyStored()}`);
  check(await page.locator("#llm-remember").count() === 0, "there is still a 'remember' option");
  const callsBefore = mock.calls;
  await page.reload();
  await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  const after = await page.evaluate(() => ({ moves: window.__play.game.moves.length, llm: window.__play.game.llmMoves.length, log: window.__play.game.state.log.length }));
  check(after.moves === before.moves && after.llm >= before.llm && after.log >= before.log, `reload lost the game: ${JSON.stringify({ before, after })}`);
  check(await page.locator("#llm-key-dialog").evaluate((d) => d.open), "no key dialog after a reload");
  check(!(await play()).llm.hasKey, "the key survived a reload");
  check(mock.calls === callsBefore, "the restored game asked the model again");
  await page.fill("#llm-key", KEY);
  await page.click("#llm-key-ok");
  check((await keyStored()).length === 0, `the key is stored: ${await keyStored()}`);
  check(/kept only while this page is open, never saved/.test(await page.textContent("#llm-fields")), "the note does not say the key is never saved");

  // Daily challenges stay LLM-free, from the setup dialog and by link.
  await page.click("#btn-new");
  await page.check('input[name="mode"][value="daily"]');
  page.once("dialog", (d) => d.accept()); // "Start a new game? The current one will be lost."
  await page.click("#setup-start");
  await page.waitForFunction(() => window.__play.daily !== null, null, { timeout: 10_000 });
  check(!(await play()).seats.includes("llm") && !(await page.locator("#llm-bar").count()), "the daily challenge has an LLM seat");
  await page.goto(`${origin}/?daily=1&llm=1`);
  await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
  check(!(await play()).seats.includes("llm"), "?daily=1&llm=1 seated an LLM");
  // A shared link to an LLM game opens it and asks for the key (links with the old &llm=1 too).
  for (const extra of ["", "&llm=1"]) {
    await page.evaluate(() => localStorage.clear());
    const calls = mock.calls;
    await page.goto(`${origin}/?seed=9&seats=you,llm:anthropic/claude-opus-5.5,heuristic${extra}`);
    await page.waitForFunction(() => window.__play !== undefined, null, { timeout: 15_000 });
    check((await play()).seats.join() === "human,llm,heuristic", `a link with an LLM seat${extra} did not open it`);
    check(await page.locator("#llm-key-dialog").evaluate((d) => d.open), `a link with an LLM seat${extra} does not ask for the key`);
    check(mock.calls === calls, "a call was made without a key");
  }
} catch (e) {
  problems.push(`test crashed: ${e.stack ?? e}`);
} finally {
  // The key: only in the Authorization header of requests to openrouter.ai.
  const hosts = new Set();
  for (const r of requests) {
    const url = new URL(r.url());
    hosts.add(url.host);
    const headers = await r.allHeaders().catch(() => r.headers());
    const body = r.postData() ?? "";
    const toOpenRouter = url.origin === "https://openrouter.ai";
    for (const k of [KEY, KEY2, OLD_KEY, MGMT_KEY]) {
      if (r.url().includes(k)) problems.push(`the key is in a URL: ${url.origin}${url.pathname}`);
      if (body.includes(k)) problems.push(`the key is in a request body to ${url.origin}`);
      for (const [h, v] of Object.entries(headers)) {
        if (v.includes(k) && !(toOpenRouter && h.toLowerCase() === "authorization")) problems.push(`the key is in header ${h} of a request to ${url.origin}`);
      }
    }
    if (toOpenRouter && !/^Bearer sk-or-v1-handel-test-/.test(headers.authorization ?? "")) problems.push("a request to OpenRouter without the key");
  }
  const outside = [...hosts].filter((h) => h !== new URL(origin).host && h !== "openrouter.ai");
  if (outside.length) problems.push(`requests to other hosts: ${outside.join(", ")}`);
  if (!requests.some((r) => r.url().startsWith("https://openrouter.ai/api/v1/chat/completions"))) problems.push("no request reached the mocked OpenRouter");
  await browser.close();
  server.close();
}

if (problems.length) {
  console.error(`LLM play test FAILED (${problems.length}):\n- ` + problems.join("\n- "));
  process.exit(1);
}
console.log(`LLM play test passed: ${mock.calls} mocked OpenRouter calls, ${requests.length} requests checked for the key` + (shots ? `; screenshots in ${shots}` : ""));
