// Game loop: a port of `play_game` and `bot_seed` from handel/runner.py.
import type { Action } from "./actions.js";
import { apply, legalActions, netWorth, newGame } from "./rules.js";
import { DEFAULT_CONFIG, GameState, Phase, type GameConfig } from "./state.js";

export interface Agent {
  name: string;
  choose(state: GameState, player: number, legal: Action[]): Action;
}

export interface GameResult {
  seed: number;
  agents: string[];
  winner: number;
  end_reason: string;
  rounds: number;
  turns: number;
  decisions: number;
  net_worth: number[];
  cash: number[];
  bankrupt_order: number[];
  trades_proposed: number;
  trades_accepted: number;
  counteroffers: number;
  promises: number;
}

/** Deterministic, distinct RNG seed for the bot in `seat` of game `gameSeed` (may exceed 2^53: a bigint). */
export function botSeed(gameSeed: number | bigint, seat: number): bigint {
  return BigInt(gameSeed) * 1_000_003n + BigInt(seat) * 7_919n + 1n;
}

/** True when the only legal action can be applied without asking the agent. */
export function isForced(s: GameState, acts: Action[]): boolean {
  if (acts.length !== 1) return false;
  const cfg = s.config;
  return s.phase !== Phase.MANAGE || s.trades_this_turn >= cfg.max_trades_per_turn
    || s.manage_actions >= cfg.max_manage_actions;
}

export class GameAborted extends Error {}

/** Play one game to completion. `onRound` is called with the state each time a new round starts. */
export function playGame(agents: Agent[], seed = 0, config: GameConfig = DEFAULT_CONFIG, record = false,
  maxDecisions = 250_000, onRound?: (s: GameState) => void): { result: GameResult; state: GameState } {
  const s = newGame(agents.length, seed, config, record);
  let decisions = 0, proposed = 0, accepted = 0, countered = 0, promised = 0;
  let lastRound = s.round;
  while (s.phase !== Phase.GAME_OVER) {
    const p = s.decision_player;
    const acts = legalActions(s, p);
    let a: Action;
    if (isForced(s, acts)) {
      a = acts[0];
    } else {
      a = agents[p].choose(s, p, acts);
      decisions += 1;
      if (decisions > maxDecisions) throw new GameAborted(`game ${seed} exceeded ${maxDecisions} decisions`);
      if (a.type === "ProposeTrade") { proposed += 1; promised += a.offer.promises.length; }
      else if (a.type === "CounterTrade") { countered += 1; promised += a.offer.promises.length; }
      else if (a.type === "AcceptTrade") accepted += 1;
    }
    apply(s, a);
    if (onRound && s.round !== lastRound && !s.is_over) {
      lastRound = s.round;
      onRound(s);
    }
  }
  const result: GameResult = {
    seed, agents: agents.map((a) => a.name), winner: s.winner, end_reason: s.end_reason, rounds: s.round, turns: s.turn,
    decisions, net_worth: s.players.map((_, q) => netWorth(s, q)), cash: s.players.map((pl) => pl.cash),
    bankrupt_order: [...s.bankrupt_order], trades_proposed: proposed, trades_accepted: accepted,
    counteroffers: countered, promises: promised,
  };
  return { result, state: s };
}
