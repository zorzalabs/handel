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
