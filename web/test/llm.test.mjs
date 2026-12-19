// The browser's LLM player (src/llm) in Node: the OpenRouter client (the key only in the Authorization
// header, cost, retries, timeouts, a refused key, a management key, the spending cap) and the agent's fallbacks.
//   node --test test/
import { test } from "node:test";
import assert from "node:assert/strict";
import * as lib from "../dist/handel.mjs";

const { OpenRouterClient, OPENROUTER_URL, KEY_INFO_URL, MANAGEMENT_KEY, LLMAgent, LLMError, LLMFatalError, ScriptedClient, HeuristicBot,
  legalActions, isForced, apply, newGame, Phase, redact, extractJson, resolveProperty, ReplyError, pyRepr } = lib;

const KEY = "sk-or-v1-test-0123456789abcdef";
const reply = (content, usage = { prompt_tokens: 1000, completion_tokens: 50, cost: 0.0012 }) =>
  new Response(JSON.stringify({ model: "x/y", choices: [{ message: { content } }], usage }), { status: 200 });
const noSleep = async () => {};

function fakeFetch(responses) {
  const seen = [];
  const f = async (url, init) => {
    seen.push({ url, init });
    const r = responses.shift();
    if (typeof r === "function") return r(init);
    if (r instanceof Error) throw r;
    return r;
  };
  f.seen = seen;
  return f;
}

test("the key goes only into the Authorization header of a request to OpenRouter", async () => {
  const f = fakeFetch([reply('{"action": "buy"}')]);
  const c = new OpenRouterClient(KEY, { fetch: f, sleep: noSleep });
  const out = await c.complete("anthropic/claude-haiku-5.5", [{ role: "user", content: "hi" }], { max_tokens: 4000 });
  assert.equal(out.text, '{"action": "buy"}');
  assert.equal(f.seen.length, 1);
  const { url, init } = f.seen[0];
  assert.equal(url, OPENROUTER_URL);
  assert.equal(new URL(url).hostname, "openrouter.ai");
  assert.equal(init.headers.Authorization, `Bearer ${KEY}`);
  assert.ok(!init.body.includes(KEY) && !url.includes(KEY));
  assert.deepEqual(JSON.parse(init.body), { model: "anthropic/claude-haiku-5.5", messages: [{ role: "user", content: "hi" }], max_tokens: 4000 });
  assert.equal(init.credentials, "omit");
  assert.equal(out.costUsd, 0.0012);
  assert.ok(out.costKnown);
  assert.equal(c.spentUsd, 0.0012);
});

test("cost: reported by OpenRouter, else from a known price, else unknown", async () => {
  const usage = { prompt_tokens: 2_000_000, completion_tokens: 100_000 };
  const f = fakeFetch([reply("{}", usage), reply("{}", usage)]);
  const c = new OpenRouterClient(KEY, { fetch: f, pricing: { "a/b": { input: 0.1, output: 0.5 } } });
  const priced = await c.complete("a/b", []);
  assert.ok(Math.abs(priced.costUsd - 0.25) < 1e-12 && priced.costKnown);
  const unknown = await c.complete("c/d", []);
  assert.equal(unknown.costUsd, 0);
  assert.equal(unknown.costKnown, false);
});

test("retries on rate limits and server errors, then gives up with an LLMError", async () => {
  const err = (s) => new Response(JSON.stringify({ error: { message: "busy", code: s } }), { status: s });
  const f = fakeFetch([err(429), err(502), reply("ok")]);
  const c = new OpenRouterClient(KEY, { fetch: f, sleep: noSleep });
  assert.equal((await c.complete("m", [])).text, "ok");
  const g = fakeFetch([err(500), new TypeError("Failed to fetch"), err(503)]);
  const c2 = new OpenRouterClient(KEY, { fetch: g, sleep: noSleep });
  await assert.rejects(c2.complete("m", []), (e) => e instanceof LLMError && !(e instanceof LLMFatalError) && /HTTP 503: busy/.test(e.message));
  assert.equal(g.seen.length, 3);
});

test("a call that takes too long fails after the timeout, without retrying", async () => {
  const hang = (init) => new Promise((_, reject) => init.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError"))));
  const f = fakeFetch([hang, hang]);
  const c = new OpenRouterClient(KEY, { fetch: f, timeoutMs: 30, sleep: noSleep });
  await assert.rejects(c.complete("m", []), (e) => e instanceof LLMError && /no answer within/.test(e.message));
  assert.equal(f.seen.length, 1);
});

const keyInfo = (data) => new Response(JSON.stringify({ data }), { status: 200 });
const refused = (message) => new Response(JSON.stringify({ error: { message, code: 401 } }), { status: 401 });

test("a refused key stops all later calls; a new key lets them go on", async () => {
  const f = fakeFetch([refused("No auth credentials found"), new Response("{}", { status: 401 }), reply("ok")]);
  const c = new OpenRouterClient(KEY, { fetch: f, sleep: noSleep });
  await assert.rejects(c.complete("m", []), (e) => e instanceof LLMFatalError && /refused the key \(HTTP 401: No auth credentials found\)/.test(e.message));
  await assert.rejects(c.complete("m", []), LLMFatalError);
  assert.equal(f.seen.length, 2); // the call, then OpenRouter's description of the key (is it a management key?)
  assert.ok(!c.stopped.includes(KEY));
  c.setKey("sk-or-v1-other");
  assert.equal((await c.complete("m", [])).text, "ok");
  assert.equal(f.seen[2].init.headers.Authorization, "Bearer sk-or-v1-other");
});

test("a management key gets a clear message, not OpenRouter's raw error", async () => {
  // OpenRouter's documented answer to a chat call made with a management key
  let f = fakeFetch([refused("User not found.")]);
  let c = new OpenRouterClient(KEY, { fetch: f, sleep: noSleep });
  await assert.rejects(c.complete("m", []), (e) => e instanceof LLMFatalError && e.message === MANAGEMENT_KEY);
  assert.equal(c.stopped, MANAGEMENT_KEY);
  assert.equal(MANAGEMENT_KEY, "This is a management key. Create a normal API key with a credit limit instead");
  assert.equal(f.seen.length, 1);
  // any other refusal: OpenRouter's description of the key says whether it is one
  f = fakeFetch([refused("Invalid API key"), keyInfo({ label: "admin", is_management_key: true })]);
  c = new OpenRouterClient(KEY, { fetch: f, sleep: noSleep });
  await assert.rejects(c.complete("m", []), (e) => e.message === MANAGEMENT_KEY);
  const { url, init } = f.seen[1];
  assert.equal(url, KEY_INFO_URL);
  assert.equal(new URL(url).hostname, "openrouter.ai");
  assert.equal(init.method, "GET");
  assert.equal(init.credentials, "omit");
  assert.deepEqual(init.headers, { Authorization: `Bearer ${KEY}` });
  assert.ok(!url.includes(KEY) && init.body === undefined);
  // the older name of the field counts too; a normal key, or no answer, keeps OpenRouter's message
  for (const [info, managed] of [[keyInfo({ is_provisioning_key: true }), true], [keyInfo({ is_management_key: false }), false],
    [new Response("not json", { status: 200 }), false], [new Error("offline"), false]]) {
    c = new OpenRouterClient(KEY, { fetch: fakeFetch([refused("Invalid API key"), info]), sleep: noSleep });
    await assert.rejects(c.complete("m", []), LLMFatalError);
    assert.equal(c.stopped, managed ? MANAGEMENT_KEY : "OpenRouter refused the key (HTTP 401: Invalid API key)");
  }
  // no credit (402) is never taken for a management key
  f = fakeFetch([new Response(JSON.stringify({ error: { message: "Insufficient credits", code: 402 } }), { status: 402 })]);
  c = new OpenRouterClient(KEY, { fetch: f, sleep: noSleep });
  await assert.rejects(c.complete("m", []), (e) => /no credit left/.test(e.message));
  assert.equal(f.seen.length, 1);
});

test("the spending cap stops calls before they are made", async () => {
  const f = fakeFetch([reply("a", { prompt_tokens: 1, completion_tokens: 1, cost: 0.6 }), reply("b")]);
  const c = new OpenRouterClient(KEY, { fetch: f, capUsd: 0.5 });
  await c.complete("m", []);
  await assert.rejects(c.complete("m", []), (e) => e instanceof LLMFatalError && /spending cap for this game \(\$0\.50\)/.test(e.message));
  assert.equal(f.seen.length, 1);
  c.setCap(1);
  assert.equal((await c.complete("m", [])).text, "b");
});

/** A game state at the first non-forced decision of seat `seat`. */
function stateAt(seat, phase) {
  for (let seed = 0; seed < 50; seed++) {
    const s = newGame(4, seed, undefined, true);
    const bots = [0, 1, 2, 3].map((i) => new HeuristicBot(i + 1));
    for (let n = 0; n < 3000 && s.phase !== Phase.GAME_OVER; n++) {
      const p = s.decision_player, acts = legalActions(s, p);
      if (p === seat && s.phase === phase && !isForced(s, acts)) return s;
      apply(s, isForced(s, acts) ? acts[0] : bots[p].choose(s, p, acts));
    }
  }
  throw new Error("no such state");
}

test("a failed call hands the decision to the fallback bot, and the note says so", async () => {
  const s = stateAt(1, Phase.BUY);
  const failing = { complete: async () => { throw new LLMError("no answer within 90 s"); } };
  const bot = new HeuristicBot(7);
  const agent = new LLMAgent(failing, "anthropic/claude-haiku-5.5", { fallback: bot });
  const legal = legalActions(s, 1);
  const a = await agent.decide(s, 1, legal);
  assert.deepEqual(a, new HeuristicBot(7).choose(s, 1, legal));
  assert.equal(agent.note.fallback, "api");
  assert.match(agent.note.error, /no answer/);
  // Without a fallback bot: the Python behaviour (the safe default; a refused key ends the game).
  const plain = new LLMAgent(failing, "m");
  assert.deepEqual(await plain.decide(s, 1, legal), { type: "DeclineBuy", pos: s.pending_buy });
  const refused = new LLMAgent({ complete: async () => { throw new LLMFatalError("OpenRouter refused the key"); } }, "m");
  await assert.rejects(refused.decide(s, 1, legal), LLMFatalError);
});

test("two invalid replies play the safe default, as in Python", async () => {
  const s = stateAt(2, Phase.BUY);
  const client = new ScriptedClient(["I'd buy it!", '{"action": "teleport"}']);
  const agent = new LLMAgent(client, "m", { fallback: new HeuristicBot(1) });
  const a = await agent.decide(s, 2, legalActions(s, 2));
  assert.deepEqual(a, { type: "DeclineBuy", pos: s.pending_buy });
  assert.equal(agent.note.fallback, "invalid");
  assert.match(client.calls[1][3].content, /^Your reply was invalid: no valid JSON object found in the reply\. Reply again/);
});

test("the system prompt carries a cache breakpoint when asked (Anthropic models)", async () => {
  const s = stateAt(1, Phase.BUY);
  const client = new ScriptedClient(['{"action": "decline", "reasoning": "Keep the cash."}']);
  const agent = new LLMAgent(client, "anthropic/claude-sonnet-5.5", { cacheSystem: true });
  await agent.decide(s, 1, legalActions(s, 1));
  const sys = client.calls[0][0];
  assert.equal(sys.role, "system");
  assert.deepEqual(sys.content[0].cache_control, { type: "ephemeral" });
  assert.match(sys.content[0].text, /^You are playing HANDEL/);
  assert.equal(agent.note.reasoning, "Keep the cash.");
});

test("reply parsing details and the page's wording filter", () => {
  assert.deepEqual(extractJson('Sure! ```json\n{"a": {"b": "}"}}\n``` done'), { a: { b: "}" } });
  assert.deepEqual(extractJson('x {bad} y {"ok": 1}'), { ok: 1 });
  assert.equal(resolveProperty("lodz"), 21);
  assert.equal(resolveProperty("Krakow (#32)"), 32);
  assert.throws(() => resolveProperty("Atlantis"), (e) => e instanceof ReplyError && e.message === "unknown property 'Atlantis'");
  assert.equal(pyRepr(["it's", null, true, 3]), `["it's", None, True, 3]`);
  const word = "Mono" + "poly";
  assert.equal(redact(`A ${word} on Polder; two ${word.toLowerCase().replace("y", "ies")}.`), "A Full set on Polder; two full sets.");
});
