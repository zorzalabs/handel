// The play page's game model (src/play/game.ts), run headless in Node:
//   node --test test/
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as lib from "../dist/handel.mjs";

const { PlayGame, Policy, HeuristicBot, makeBot, RLAgent, botSeed, playGame, eventText, Names } = lib;
const policy = Policy.fromBytes(readFileSync(new URL("../public/models/handel_rl_final.bin", import.meta.url)));
const SEATS = [{ kind: "human", name: "You" }, { kind: "rl", name: "RL agent" },
  { kind: "heuristic", name: "Heuristic 1" }, { kind: "heuristic", name: "Heuristic 2" }];

/** Play a PlayGame to the end, the human's moves chosen by `bot`; optionally save and restore after `restoreAt` moves. */
function playOut(seed, bot, restoreAt = -1) {
  let g = new PlayGame(seed, SEATS, policy);
  const steps = [];
  while (!g.over) {
    if (g.waiting) {
      steps.push(g.play(bot.choose(g.state, g.human, g.legal())));
      if (g.moves.length === restoreAt) {
        const saved = JSON.parse(JSON.stringify(g.save()));
        const back = PlayGame.restore(saved, policy);
        // The restored game is at the same point; continue with it.
        while (!g.over && !g.waiting) steps.push(g.stepAuto());
        assert.deepEqual(back.state.log, g.state.log);
        g = back;
      }
    } else steps.push(g.stepAuto());
  }
  return { g, steps };
}

test("a human seat played by the heuristic bot gives the same game as the bot itself", () => {
  for (const seed of [1, 2, 3]) {
    const { g } = playOut(seed, new HeuristicBot(botSeed(seed, 0)));
    const agents = [makeBot("heuristic", botSeed(seed, 0)), new RLAgent(policy, botSeed(seed, 1), "RL agent"),
      makeBot("heuristic", botSeed(seed, 2)), makeBot("heuristic", botSeed(seed, 3))];
    const { state } = playGame(agents, seed, undefined, true);
    assert.deepEqual(g.state.log, state.log, `seed ${seed}`);
  }
});

test("a saved game restores to the same position and plays on identically", () => {
  const seed = 5;
  const whole = playOut(seed, new HeuristicBot(botSeed(seed, 0)));
  const restored = playOut(seed, new HeuristicBot(botSeed(seed, 0)), 15);
  assert.ok(whole.g.moves.length > 15);
  assert.deepEqual(restored.g.state.log, whole.g.state.log);
});

test("illegal moves are refused, and every event of a game has a line or is deliberately silent", () => {
  const g = new PlayGame(9, SEATS, policy);
  while (!g.waiting) g.stepAuto();
  assert.match(g.check({ type: "Build", pos: 1 }) ?? "", /./);
  assert.throws(() => g.play({ type: "Build", pos: 1 }));
  const { g: done, steps } = playOut(9, new HeuristicBot(botSeed(9, 0)));
  const silent = new Set(["end_turn", "game_start", "promise"]);
  for (const e of done.state.log) assert.ok(silent.has(e.ev) || eventText(e, done.names), `no text for ${e.ev}`);
  const reasons = steps.filter((s) => s.reason);
  assert.ok(reasons.some((s) => s.reason.options?.length), "the RL agent explains its decisions");
  assert.ok(new Names(["You", "P1"], 0).sv(0, "rolls", "roll") === "You roll");
});

const { utilityParts, tradeUtility, threshold, Phase, dailyNumber, dailySeed, dailySeats, dailyDate, DAILY_START,
  summarize, shareText, shareLink, record, emptyStats, tableKey, parseStats, MAX_RL_PLAYERS } = lib;

test("bot voices: the parts of the valuation add up to it, and every answer has a filled-in line", () => {
  const seats = [{ kind: "human", name: "You" }, { kind: "heuristic", name: "Heuristic 1" },
    { kind: "heuristic", name: "Heuristic 2" }, { kind: "heuristic_notrade", name: "No-trade bot" }];
  const verdicts = new Set();
  let answers = 0;
  for (const seed of [11, 12, 13, 14, 15, 16]) {
    const g = new PlayGame(seed, seats, policy);
    const me = new HeuristicBot(botSeed(seed, 0));
    while (!g.over) {
      if (g.waiting) {
        // Now and then a lowball offer for one of a bot's squares, so that the bots counter too.
        const s = g.state;
        // Or a square of ours that the bot wants for its set, at three times its price.
        const them = 1 + (s.turn % 3);
        const wanted = s.owner.findIndex((o, k) => o === 0 && !s.houses[k] && lib.BOARD[k].group >= 0
          && lib.GROUP_MEMBERS[lib.BOARD[k].group].some((q) => s.owner[q] === them));
        const asked = s.turn % 4 === 0 ? wanted : s.owner.findIndex((o, k) => o === them && !s.houses[k]);
        const low = { type: "ProposeTrade", offer: s.turn % 4 === 0
          ? lib.tradeOffer({ proposer: 0, responder: them, give_props: [asked], take_cash: 3 * lib.BOARD[Math.max(asked, 0)].price })
          : lib.tradeOffer({ proposer: 0, responder: them, take_props: [asked], give_cash: 10 }) };
        if (s.phase === Phase.MANAGE && s.trades_this_turn === 0 && s.turn % 2 === 0 && asked >= 0 && !g.check(low)) g.play(low);
        else g.play(me.choose(s, g.human, g.legal()));
        continue;
      }
      const s = g.state, p = s.decision_player;
      if (s.phase === Phase.TRADE_RESPONSE && s.trade) {
        const u = utilityParts(s, p, s.trade, 0);
        assert.ok(Math.abs(u.base + u.mySets + u.theirSets + u.cash + u.interest + u.reserve - u.total) < 1e-9);
        assert.equal(u.total, tradeUtility(s, p, s.trade, 0));
      }
      const step = g.stepAuto();
      if (!step.answered || step.human) continue;
      const r = step.reason;
      assert.ok(r?.voice && r.details, `seat ${step.player} answered ${step.action.type} without a voice`);
      assert.doesNotMatch(r.voice + r.details, /[{}]|undefined|NaN|-0 fl|\+-|\s\./);
      verdicts.add(step.action.type);
      answers++;
      if (step.action.type === "AcceptTrade") assert.match(r.details, /In all \+/);
      if (seats[step.player].kind === "heuristic_notrade") assert.notEqual(step.action.type, "CounterTrade");
    }
  }
  assert.ok(answers > 20, `only ${answers} trade answers`);
  assert.deepEqual([...verdicts].sort(), ["AcceptTrade", "CounterTrade", "RejectTrade"]);
});

test("a restored game gives back every step with the same reasons", () => {
  const seed = 21;
  const bot = new HeuristicBot(botSeed(seed, 0));
  const g = new PlayGame(seed, SEATS, policy);
  const live = [];
  while (!g.over && g.moves.length < 60) live.push(g.waiting ? g.play(bot.choose(g.state, g.human, g.legal())) : g.stepAuto());
  while (!g.over && !g.waiting) live.push(g.stepAuto());
  const again = [];
  const back = PlayGame.restore(JSON.parse(JSON.stringify(g.save())), policy, (step) => again.push(step));
  assert.deepEqual(back.state.log, g.state.log);
  assert.deepEqual(again.map((x) => [x.player, x.events, x.reason]), live.map((x) => [x.player, x.events, x.reason]));
  assert.ok(again.some((x) => x.reason?.voice) && again.some((x) => x.reason?.options));
  // the opening roll is reported once: in `opening`, not again with the first step
  const all = [...back.opening, ...again.flatMap((x) => x.events)];
  assert.deepEqual(all, back.state.log);
});

test("tables: 2 to 6 players, the RL agent at tables of up to four", () => {
  const human = { kind: "human", name: "You" };
  const h = (k) => ({ kind: "heuristic", name: "H" + k });
  assert.throws(() => new PlayGame(1, [human], policy));
  assert.throws(() => new PlayGame(1, [human, h(1), h(2), h(3), h(4), h(5), h(6)], policy));
  assert.throws(() => new PlayGame(1, [human, { kind: "rl", name: "RL" }, h(1), h(2), h(3)], policy), /RL agent/);
  assert.equal(MAX_RL_PLAYERS, 4);
  const six = new PlayGame(1, [h(1), h(2), human, h(3), { kind: "random", name: "R" }, { kind: "always_buy", name: "B" }], policy);
  assert.equal(six.human, 2);
});

test("the daily challenge is the same everywhere, one per UTC day", () => {
  // Daily #1 is launch day; changing it would change every daily's game and break shared links.
  assert.equal(new Date(DAILY_START).toISOString(), "2026-12-17T00:00:00.000Z");
  assert.equal(dailyDate(1), "2026-12-17");
  assert.equal(dailySeed(1), 1396285709); // the seeds must not drift either
  assert.equal(dailyNumber(DAILY_START), 1);
  assert.equal(dailyNumber(DAILY_START + 86_400_000 - 1), 1);
  assert.equal(dailyNumber(DAILY_START + 2 * 86_400_000 + 5), 3);
  assert.equal(dailyDate(3), "2026-12-19");
  assert.equal(dailySeed(3), dailySeed(3));
  const seeds = new Set(Array.from({ length: 400 }, (_, i) => dailySeed(i + 1)));
  assert.equal(seeds.size, 400);
  for (let n = 1; n <= 8; n++) {
    const seats = dailySeats(n);
    assert.equal(seats.length, 4);
    assert.equal(seats.findIndex((x) => x.kind === "human"), (n - 1) % 4);
    assert.deepEqual(seats.filter((x) => x.kind !== "human").map((x) => x.kind), ["rl", "heuristic", "heuristic"]);
  }
});

test("the end of a game: standings, share text and link, stats", () => {
  const seed = 3;
  const { g } = playOut(seed, new HeuristicBot(botSeed(seed, 0)));
  const sum = summarize(g, null);
  assert.equal(sum.standings[0].seat, g.state.winner);
  assert.equal(sum.won, g.state.winner === 0);
  assert.equal(sum.rounds, g.state.end_reason === "turn_cap" ? g.state.config.max_rounds : g.state.round + 1);
  const text = shareText(sum, SEATS);
  assert.match(text, sum.won ? /^I beat Handel's RL agent (in|on net worth after) \d+ rounds$/ : /beat me (in|on net worth after) \d+ rounds$/);
  const won = { ...sum, won: true, reason: "bankruptcy", rounds: 58, daily: 3 };
  assert.equal(shareText(won, SEATS), "I beat Handel's RL agent in 58 rounds (Daily #3)");
  assert.equal(shareLink("https://x.test/play/", 7, SEATS, 3), "https://x.test/play/?daily=3");
  assert.equal(shareLink("https://x.test/play/", 7, SEATS, null), "https://x.test/play/?seed=7&seats=you,rl,heuristic,heuristic");
  assert.equal(tableKey(SEATS), "RL agent + 2 × heuristic");
  let st = record(emptyStats(), SEATS, won);
  st = record(st, SEATS, { ...won, won: false, rounds: 70 });
  assert.deepEqual(st.tables[tableKey(SEATS)], { games: 2, wins: 1, losses: 1, bestRounds: 58 });
  assert.deepEqual(st.daily[3], { won: true, rounds: 58 }); // the first try counts
  assert.deepEqual(parseStats(JSON.stringify(st)), st);
  assert.deepEqual(parseStats("{broken"), emptyStats());
});
