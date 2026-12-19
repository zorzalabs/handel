// Node check: the TypeScript LLM player (src/llm) sends exactly the prompts the Python one sends and turns
// the replies into exactly the same moves. Python plays reference games offline with a fake model
// (`python -m handel.llm.web_export`); here every game is played again with the TypeScript agent fed the
// recorded replies. Every call's messages (system prompt, decision prompt, retry after an invalid reply)
// and the whole game, event by event, must match.
//
//   node parity/llm-parity.mjs <llm-games.json.gz>
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import * as lib from "../dist/handel.mjs";

const { LLMAgent, ScriptedClient, DEFAULT_CONFIG, apply, botSeed, isForced, legalActions, makeBot, messageText, newGame, Phase } = lib;
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const ref = JSON.parse(gunzipSync(readFileSync(process.argv[2])).toString("utf8"));
const failures = [];
const fail = (what, detail) => { if (failures.length < 20) failures.push({ what, ...detail }); };
let identical = 0, calls = 0, retries = 0, events = 0;
const kinds = {};

for (const g of ref.games) {
  const where = { lineup: g.lineup.join(","), seed: g.seed };
  const config = { ...DEFAULT_CONFIG, max_rounds: g.max_rounds };
  const clients = {};
  const agents = g.lineup.map((name, i) => {
    if (name !== "llm") return makeBot(name, botSeed(g.seed, i));
    clients[i] = new ScriptedClient(g.seats[i].calls.map((c) => c.reply));
    return new LLMAgent(clients[i], "fake/trader", { name: `llm${i}`, managePolicy: g.manage_policy, historyEvents: 12 });
  });
  const s = newGame(agents.length, g.seed, config, true);
  let ok = true;
  try {
    while (s.phase !== Phase.GAME_OVER) {
      const p = s.decision_player;
      const acts = legalActions(s, p);
      const a = isForced(s, acts) ? acts[0] : agents[p] instanceof LLMAgent ? await agents[p].decide(s, p, acts) : agents[p].choose(s, p, acts);
      apply(s, a);
    }
  } catch (e) {
    ok = false;
    fail("game crashed", { ...where, error: String(e.stack ?? e) });
  }
  for (const [i, client] of Object.entries(clients)) {
    const want = g.seats[i].calls;
    if (client.calls.length !== want.length) { ok = false; fail("number of calls", { ...where, seat: i, got: client.calls.length, want: want.length }); }
    for (let k = 0; k < Math.min(client.calls.length, want.length); k++) {
      const sent = client.calls[k];
      calls++;
      if (sent.length > 2) retries++;
      const kind = /^DECISION: (\w+)$/m.exec(messageText(sent[1]))?.[1];
      kinds[kind] = (kinds[kind] ?? 0) + 1;
      if (messageText(sent[0]) !== g.seats[i].system) { ok = false; fail("system prompt", { ...where, seat: i, call: k }); }
      const got = sent.slice(1).map((m) => ({ role: m.role, content: messageText(m) }));
      if (!same(got, want[k].messages)) {
        ok = false;
        const j = got.findIndex((m, x) => !same(m, want[k].messages[x]));
        const a = got[j]?.content ?? "", b = want[k].messages[j]?.content ?? "";
        let c = 0;
        while (c < a.length && a[c] === b[c]) c++;
        fail("messages", { ...where, seat: i, call: k, message: j, got: a.slice(Math.max(0, c - 80), c + 120), want: b.slice(Math.max(0, c - 80), c + 120) });
      }
    }
  }
  events += g.log.length;
  const k = s.log.findIndex((e, x) => !same(e, g.log[x]));
  if (k >= 0 || s.log.length !== g.log.length) {
    ok = false;
    const at = k >= 0 ? k : Math.min(s.log.length, g.log.length);
    fail("game log", { ...where, event: at, got: s.log[at] ?? null, want: g.log[at] ?? null });
  }
  if (ok) identical++;
}

const report = { games: ref.games.length, games_identical: identical, llm_calls_compared: calls, retries_compared: retries,
  calls_by_kind: kinds, events_compared: events, failures };
console.log(JSON.stringify(report, null, 2));
const good = failures.length === 0 && identical === ref.games.length && calls > 0;
if (!good) console.error("LLM parity FAILED");
process.exit(good ? 0 : 1);
