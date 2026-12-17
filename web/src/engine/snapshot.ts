// A game state as plain JSON data and back, to hand it to a Web Worker or keep it in storage.
import { PyRandom } from "./pyrandom.js";
import { GameState } from "./state.js";

export interface StateSnapshot {
  [field: string]: unknown;
  rng: { mt: number[]; index: number };
}

const COPIED = ["owner", "houses", "mortgaged", "houses_left", "hotels_left", "decks", "current", "phase", "stage",
  "round", "turn", "doubles", "roll_again", "last_roll", "stored_roll", "pending_buy", "debts", "trade",
  "trades_this_turn", "trade_id", "thread", "manage_actions", "winner", "end_reason", "bankrupt_order",
  "forced_dice"] as const;

/** Everything in `s` except its event log, as JSON-safe data. */
export function toSnapshot(s: GameState): StateSnapshot {
  const st = s.rng.getstate();
  const out: StateSnapshot = { config: s.config, seed: s.seed, players: s.players, rng: { mt: [...st.mt], index: st.index } };
  for (const k of COPIED) out[k] = (s as unknown as Record<string, unknown>)[k];
  return JSON.parse(JSON.stringify(out));
}

/** A fresh state from a snapshot (no event log). */
export function fromSnapshot(d: StateSnapshot): GameState {
  const data = JSON.parse(JSON.stringify(d)) as Record<string, any>;
  const rng = new PyRandom(0);
  rng.setstate({ mt: Uint32Array.from(data.rng.mt), index: data.rng.index });
  const s = new GameState(data.config, data.seed, data.players, rng);
  for (const k of COPIED) (s as unknown as Record<string, unknown>)[k] = data[k];
  return s;
}
