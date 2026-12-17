// Monte Carlo win probabilities: a port of `rollout_winner` and `Estimator.win_probabilities` in
// handel/fairvalue.py (what the replay site's chart shows). Each rollout plays a copy of the state to
// the end with heuristic bots in every seat, with its own dice and reshuffled card decks.
import type { Action } from "./actions.js";
import { PyRandom } from "./pyrandom.js";
import { apply, legalActions } from "./rules.js";
import { GameAborted, botSeed, isForced, type Agent } from "./runner.js";
import { GameState, Phase } from "./state.js";
import { makeBot } from "../bots/index.js";

/** Play `s` (changed in place) to the end with `agents` (`continue_game`). */
export function continueGame(s: GameState, agents: Agent[], maxDecisions = 250_000): GameState {
  let decisions = 0;
  while (s.phase !== Phase.GAME_OVER) {
    const p = s.decision_player;
    const acts = legalActions(s, p);
    let a: Action;
    if (isForced(s, acts)) a = acts[0];
    else {
      a = agents[p].choose(s, p, acts);
      decisions += 1;
      if (decisions > maxDecisions) throw new GameAborted(`rollout exceeded ${maxDecisions} decisions`);
    }
    apply(s, a);
  }
  return s;
}

/** A copy of `s` without its event log (`bare_clone`). */
export function bareClone(s: GameState): GameState {
  const log = s.log;
  s.log = null;
  try { return s.clone(); } finally { s.log = log; }
}

/** Play a copy of `state` to the end with `policy` bots; return the winner's seat. */
export function rolloutWinner(state: GameState, seed: number | bigint, policy = "heuristic", reshuffle = true): number {
  const s = bareClone(state);
  const rng = new PyRandom(seed);
  s.rng = rng;
  s.forced_dice = null;
  if (reshuffle) for (const d of s.decks) rng.shuffle(d);
  const agents = Array.from({ length: s.num_players }, (_, q) => makeBot(policy, botSeed(BigInt(seed), q)));
  continueGame(s, agents);
  return s.winner;
}

/** Each seat's chance of winning from `state`, from `rollouts` rollouts with seeds seed * 1000003 + i. */
export function winProbabilities(state: GameState, rollouts = 200, seed = 0, policy = "heuristic"): number[] {
  const counts = new Array<number>(state.num_players).fill(0);
  for (let i = 0; i < rollouts; i++) counts[rolloutWinner(state, BigInt(seed) * 1_000_003n + BigInt(i), policy)] += 1;
  return counts.map((c) => c / rollouts);
}
