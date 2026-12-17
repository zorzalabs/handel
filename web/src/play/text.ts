// Readable text for the play page: event lines (as the replay site words them, handel/export.py),
// offers, the RL agent's options, and the reasons opponents give for their choices.
import type { Action, TradeOffer } from "../engine/actions.js";
import { BOARD, GROUP_MEMBERS, GROUPS, STATION_GROUP, UTILITY_GROUP } from "../engine/board.js";
import type { GameEvent, GameState } from "../engine/state.js";
import { ACCEPT, BUY, COUNTER_HEURISTIC, DECLINE_BUY, END, PAY_FINE, REJECT, ROLL_DOUBLES, USE_CARD, fromIndex } from "../rl/actions.js";
import type { Candidate } from "../rl/candidates.js";
import { PROPOSE_START } from "../rl/policy.js";

export const space = (pos: number): string => BOARD[pos].name;
export const fl = (x: number): string => `${x.toLocaleString("en-US")} fl`;

/** Player names with verbs that agree: the human is "You" ("You roll", "P1 rolls"). */
export class Names {
  constructor(readonly names: string[], readonly human: number) {}
  name(p: number): string { return this.names[p] ?? ""; }
  /** Subject and verb: `sv(p, "rolls", "roll")`. */
  sv(p: number, third: string, second: string): string { return `${this.name(p)} ${p === this.human ? second : third}`; }
  /** Object form: "you" for the human. */
  obj(p: number): string { return p === this.human ? "you" : this.name(p); }
}

const BANK_REASONS: Record<string, string> = { tax: "tax", card: "a card", "jail fine": "the jail fine" };

/** One readable line for an engine event (null for events not worth a line). */
export function eventText(e: GameEvent, n: Names): string | null {
  const p = typeof e.p === "number" ? e.p : -1;
  const pos = e.pos as number;
  switch (e.ev) {
    case "roll": {
      const [d1, d2] = e.dice as number[];
      return `${n.sv(p, "rolls", "roll")} ${d1} + ${d2}` + (d1 === d2 ? " (doubles)" : "");
    }
    case "move": return `${n.sv(p, "moves", "move")} to ${space(pos)}`;
    case "buy": return `${n.sv(p, "buys", "buy")} ${space(pos)} for ${e.price} fl`;
    case "decline": return `${n.sv(p, "leaves", "leave")} ${space(pos)} unsold`;
    case "pay": {
      const to = (e.to as number | null) ?? -1;
      const reason = (e.reason as string) ?? "";
      if (to < 0) return `${n.sv(p, "pays", "pay")} ${e.amount} fl for ${BANK_REASONS[reason] ?? (reason || "the bank")}`;
      const where = typeof e.pos === "number" && e.pos >= 0 && reason === "rent" ? ` at ${space(pos)}` : "";
      return `${n.sv(p, "pays", "pay")} ${n.obj(to)} ${e.amount} fl ${reason}${where}`.trimEnd();
    }
    case "salary": return `${n.sv(p, "passes", "pass")} Start: +${e.amount} fl`;
    case "card": {
      const deck = String(e.deck);
      return `${n.sv(p, "draws", "draw")} a ${deck[0] + deck.slice(1).toLowerCase()} card: ${e.text}`;
    }
    case "jailed": return `${n.sv(p, "goes", "go")} to jail`;
    case "three_doubles": return `${n.sv(p, "rolls", "roll")} a third double and ${p === n.human ? "go" : "goes"} to jail`;
    case "jail_fine": return `${n.sv(p, "pays", "pay")} the ${e.amount} fl jail fine`;
    case "jail_card_used": return `${n.sv(p, "uses", "use")} a get-out-of-jail card`;
    case "build": return `${n.sv(p, "builds", "build")} ${e.level === 5 ? "a hotel" : `house ${e.level}`} on ${space(pos)} (${e.cost} fl)`;
    case "sell_building": return `${n.sv(p, "sells", "sell")} a building on ${space(pos)} (+${e.amount} fl)`;
    case "mortgage": return `${n.sv(p, "mortgages", "mortgage")} ${space(pos)} (+${e.amount} fl)`;
    case "unmortgage": return `${n.sv(p, "lifts", "lift")} the mortgage on ${space(pos)} (${e.amount} fl)`;
    case "debt": return `${n.sv(p, "owes", "owe")} ${e.amount} fl (${e.reason}) and must raise cash`;
    case "cannot_afford": return `${n.sv(p, "cannot", "cannot")} afford ${space(pos)}`;
    case "bankrupt": {
      const cred = typeof e.creditor === "number" ? e.creditor : -1;
      return `${n.sv(p, "goes", "go")} bankrupt` + (cred >= 0 ? ` to ${n.obj(cred)}` : "");
    }
    case "trade_proposed": return `${n.sv(p, "proposes", "propose")} a trade to ${n.obj((e.offer as TradeOffer).responder)}`;
    case "trade_countered": return `${n.sv(p, "counters", "counter")}`;
    case "trade_accepted": return `${n.sv(p, "accepts", "accept")} the deal`;
    case "trade_rejected": return `${n.sv(p, "rejects", "reject")} the offer`;
    case "game_over": return n.sv(e.winner as number, "wins", "win")
      + (e.reason === "turn_cap" ? " on net worth at the turn limit" : e.reason === "bankruptcy" ? ": everyone else is bankrupt" : "");
    default: return null; // end_turn, game_start, promise
  }
}

export const KEY_EVENTS = new Set(["buy", "build", "trade_proposed", "trade_countered", "trade_accepted",
  "trade_rejected", "bankrupt", "game_over", "jailed", "mortgage"]);

const list = (props: readonly number[], cash: number): string => {
  const items = props.map(space);
  if (cash) items.push(fl(cash));
  return items.length ? items.join(", ") : "nothing";
};

/** "P1 gives Kraków, 200 fl; you give Gdańsk". */
export function offerTerms(o: TradeOffer, n: Names): string {
  return `${n.sv(o.proposer, "gives", "give")} ${list(o.give_props, o.give_cash)}; `
    + `${n.sv(o.responder, "gives", "give")} ${list(o.take_props, o.take_cash)}`;
}

/** The groups `who` holds entirely once it gets `gets` (and gives `gives` away). */
export function setsCompleted(s: GameState, who: number, gets: readonly number[], gives: readonly number[] = []): string[] {
  const groups = new Set(gets.map((p) => BOARD[p].group));
  const out: string[] = [];
  for (const g of groups) {
    const owns = (p: number) => gets.includes(p) || (s.owner[p] === who && !gives.includes(p));
    if (!GROUP_MEMBERS[g].every(owns)) continue;
    out.push(g === STATION_GROUP ? "all the stations" : g === UTILITY_GROUP ? "both utilities" : `the ${GROUPS[g].name} set`);
  }
  return out;
}

/** The RL agent's option `i` in words (`rl.seat.label`). */
export function optionLabel(i: number, s: GameState, cands: readonly Candidate[], n: Names): string {
  switch (i) {
    case BUY: return `Buy ${space(s.pending_buy)}`;
    case DECLINE_BUY: return `Decline ${space(s.pending_buy)}`;
    case PAY_FINE: return "Pay the jail fine";
    case USE_CARD: return "Use the jail card";
    case ROLL_DOUBLES: return "Roll for doubles";
    case END: return "End turn";
    case ACCEPT: return "Accept";
    case REJECT: return "Reject";
    case COUNTER_HEURISTIC: return "Counter (the heuristic bot's price)";
  }
  if (i >= PROPOSE_START) {
    const c = cands[i - PROPOSE_START];
    if (!c) return "Trade";
    const o = c.offer;
    const terms = `${list(o.give_props, o.give_cash)} for ${list(o.take_props, o.take_cash)}`;
    return c.counter ? `Counter: ${terms}` : `Offer to ${n.obj(o.responder)}: ${terms}`;
  }
  const a = fromIndex(i, s) as Extract<Action, { pos: number }>;
  const verb = { Build: "Build on", SellBuilding: "Sell a building on", Mortgage: "Mortgage", Unmortgage: "Lift the mortgage on" }[a.type as string] ?? a.type;
  return `${verb} ${space(a.pos)}`;
}

/** The value estimate as a win probability: the reward is +1 for a win, -1/(n-1) for a loss. */
export function winChance(value: number, players: number): number {
  const loss = 1 / Math.max(players - 1, 1);
  return Math.min(1, Math.max(0, (value + loss) / (1 + loss)));
}

export const pct = (x: number): string => `${Math.round(x * 100)}%`;
