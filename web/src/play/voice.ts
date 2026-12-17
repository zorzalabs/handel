// Bot voices: a short, human line for every trade answer a bot gives (accept, counter, decline),
// always built from the bot's actual reason. For the heuristic bots that reason is its valuation
// (`tradeUtility`), split here into its parts; the line names the part that decided it, and the exact
// numbers go into `details`. Lines are picked by turn and seat, never with a bot's random generator.
import { mirrored, type Action, type TradeOffer } from "../engine/actions.js";
import { BOARD, GROUP_MEMBERS, GROUPS, STATION_GROUP, UTILITY_GROUP, mortgageInterest, unmortgageCost } from "../engine/board.js";
import type { GameState } from "../engine/state.js";
import { BONUS, OPPONENT_WEIGHT, threshold, tradeUtility } from "../bots/heuristic.js";
import { fl, type Names } from "./text.js";

/** `tradeUtility` taken apart (same terms, same rules); `total` is `tradeUtility` itself. */
export interface UtilityParts {
  helpsTheirs: number[]; // groups where the deal raises the partner's set bonus without completing the set
  base: number; // property values received minus given
  mySets: number; // change in its own set bonus
  theirSets: number; // minus 0.8 x the change in the partner's set bonus
  cash: number;
  interest: number; // mortgage interest it pays on mortgaged squares it receives (negative)
  reserve: number; // penalty for dropping below its cash reserve (negative)
  total: number;
  completesMine: number[]; // groups the deal completes for it
  completesTheirs: number[]; // groups the deal completes for the partner
  losesMine: { g: number; full: boolean; near: boolean }[]; // groups whose set bonus it loses (it owned all, all but one, or some)
}

const baseValue = (s: GameState, pos: number): number =>
  (s.mortgaged[pos] ? BOARD[pos].price - unmortgageCost(BOARD[pos]) : BOARD[pos].price) + s.houses[pos] * BOARD[pos].houseCost;

export function utilityParts(s: GameState, me: number, offer: TradeOffer, buffer = 0): UtilityParts {
  const mine = me === offer.proposer;
  const other = mine ? offer.responder : offer.proposer;
  const outProps = mine ? offer.give_props : offer.take_props;
  const inProps = mine ? offer.take_props : offer.give_props;
  const cash = mine ? offer.take_cash - offer.give_cash : offer.give_cash - offer.take_cash;
  let base = 0, interest = 0;
  const shift = new Map<number, number>();
  for (const pos of inProps) {
    base += baseValue(s, pos);
    if (s.mortgaged[pos]) interest += mortgageInterest(BOARD[pos]);
    shift.set(BOARD[pos].group, (shift.get(BOARD[pos].group) ?? 0) + 1);
  }
  for (const pos of outProps) {
    base -= baseValue(s, pos);
    shift.set(BOARD[pos].group, (shift.get(BOARD[pos].group) ?? 0) - 1);
  }
  let mySets = 0, theirBonus = 0;
  const completesMine: number[] = [], completesTheirs: number[] = [], helpsTheirs: number[] = [];
  const losesMine: UtilityParts["losesMine"] = [];
  for (const [g, d] of shift) {
    if (d === 0) continue;
    const size = GROUP_MEMBERS[g].length;
    let m = 0, t = 0;
    for (const pos of GROUP_MEMBERS[g]) { if (s.owner[pos] === me) m++; else if (s.owner[pos] === other) t++; }
    mySets += BONUS[g][m + d] - BONUS[g][m];
    theirBonus += BONUS[g][t - d] - BONUS[g][t];
    if (m + d === size) completesMine.push(g);
    if (t - d === size) completesTheirs.push(g);
    else if (BONUS[g][t - d] > BONUS[g][t]) helpsTheirs.push(g);
    if (d < 0 && BONUS[g][m + d] < BONUS[g][m]) losesMine.push({ g, full: m === size, near: m === size - 1 });
  }
  const cashAfter = s.players[me].cash + cash - interest;
  const reserve = cashAfter < buffer ? -0.5 * (buffer - cashAfter) : 0;
  return { base, mySets, theirSets: -OPPONENT_WEIGHT * theirBonus, cash, interest: -interest, reserve,
    total: tradeUtility(s, me, offer, buffer), completesMine, completesTheirs, helpsTheirs, losesMine };
}

export const setName = (g: number): string => (g === STATION_GROUP ? "stations" : g === UTILITY_GROUP ? "utilities" : `${GROUPS[g].name} set`);

type Story = "your_set" | "your_near" | "my_set" | "near_set" | "keep_set" | "reserve" | "price" | "small";

const LINES: Record<string, Record<string, string[]>> = {
  heuristic: {
    your_set: ["Not a chance, that finishes {their} {set}.", "And hand {them} the whole {set}? No thanks."],
    your_near: ["That gets you closer to {their} {set}. Not at that price.", "And help you toward the {set}? You'll have to pay more."],
    my_set: ["No. My {set} stays together.", "Break up my {set}? Not for that."],
    near_set: ["I'm one street from the {set}. That one stays with me.", "No, I need it to finish my {set}."],
    keep_set: ["I'm collecting the {set}. {Props} {is} not for sale.", "No, I'm building toward the {set}."],
    cannot: ["I'd take it, but I can't cover it right now."],
    reserve: ["I can't spare that much cash right now. Rent comes due.", "That would leave me too short on cash."],
    price: ["Too cheap. {Props} {is} worth more than that to me.", "Not at that price."],
    price_pay: ["That's more than it's worth to me.", "Too steep for me."],
    small: ["Close, but there's not enough in it for me.", "Almost. Not quite worth it to me."],
    // a counter opens with the reason it wants a better price, then names the cash
    counter_your_set: ["That finishes {their} {set}, so it costs more."],
    counter_your_near: ["That gets you closer to {their} {set}, so it costs more."],
    counter_my_set: ["My {set} doesn't come cheap."],
    counter_near_set: ["I need that one for my {set}, so it costs more."],
    counter_keep_set: ["I'm collecting the {set}, so it costs more."],
    counter_reserve: ["I need to keep some cash for rent."],
    counter_price: ["Not at that price."],
    counter_price_pay: ["Not at that price."],
    counter_small: ["Close."],
    pay_me: ["Make it {cash} from you and we have a deal.", "{Cash} from you and it's a deal."],
    pay_you: ["I can pay you {cash}, not more.", "{Cash} from me, and it's a deal."],
    swap: ["A straight swap, no cash, and we have a deal."],
    accept_set: ["Deal! That finishes my {set}.", "Yes, I've been waiting for that. My {set} is complete."],
    accept: ["Fair price. Deal.", "You've got a deal."],
  },
  heuristic_notrade: {
    your_set: ["No. That finishes {their} {set}. I don't haggle."],
    your_near: ["No. That gets you closer to the {set}. I don't haggle."],
    my_set: ["No. My {set} stays together. I don't haggle."],
    near_set: ["No. I need that street for my {set}. I don't haggle."],
    keep_set: ["No. I'm collecting the {set}. I don't haggle."],
    cannot: ["I'd take it, but I can't cover it."],
    reserve: ["No. I keep my cash. I don't haggle."],
    price: ["No. Not at that price, and I don't haggle."],
    price_pay: ["No. Too steep, and I don't haggle."],
    small: ["No. Not enough in it for me, and I don't haggle."],
    accept_set: ["Fine. That finishes my {set}. Deal."],
    accept: ["Fine. Deal."],
  },
  always_buy: { decline: ["I buy property. I don't trade it.", "Nothing's for sale. Ever."] },
  random: { decline: ["Coin says no.", "Nah. (I flipped a coin.)"], accept: ["Coin says yes!", "Why not? (I flipped a coin.)"],
    counter: ["The coin says I counter."] },
};

const pick = (xs: string[], s: GameState, me: number) => xs[(s.turn * 7 + me * 3) % xs.length];

function fill(t: string, v: Record<string, string>): string {
  return t.replace(/\{(\w+)\}/g, (_, k: string) => {
    const key = k.charAt(0).toLowerCase() + k.slice(1);
    const val = v[key] ?? "";
    return k.charAt(0) === k.charAt(0).toUpperCase() ? val.charAt(0).toUpperCase() + val.slice(1) : val;
  });
}

const signed = (x: number) => {
  const r = Math.round(x) || 0; // no "-0"
  return r >= 0 ? `+${fl(r)}` : `−${fl(-r)}`;
};

export interface Voice { line: string; details: string }

/**
 * The voice of the bot in seat `me` (`kind` is its bot name) answering `offer` with `action`.
 * `buffer` is the heuristic bot's cash reserve this turn (unused for other bots).
 */
export function botVoice(kind: string, s: GameState, me: number, offer: TradeOffer, action: Action, buffer: number,
  names: Names, countersLeft: boolean): Voice {
  const verdict = action.type === "AcceptTrade" ? "accept" : action.type === "CounterTrade" ? "counter" : "decline";
  if (kind === "random") {
    return { line: pick(LINES.random[verdict], s, me), details: "The random bot picks among its legal moves at random." };
  }
  if (kind === "always_buy") return { line: pick(LINES.always_buy.decline, s, me), details: "This bot rejects every trade offer." };
  const partner = offer.proposer === me ? offer.responder : offer.proposer;
  const u = utilityParts(s, me, offer, buffer);
  const thr = threshold(offer);
  const their = partner === names.human ? "your" : `${names.name(partner)}'s`;
  const them = names.obj(partner);
  const gives = (offer.proposer === me ? offer.give_props : offer.take_props).map((p) => BOARD[p].name);
  const v: Record<string, string> = { their, them, props: gives.join(" and ") || "it", is: gives.length > 1 ? "are" : "is" };
  const lines = LINES[kind] ?? LINES.heuristic;
  let line: string;
  if (verdict === "accept") {
    const g = u.completesMine[0];
    line = g !== undefined && u.mySets > 0 ? fill(pick(lines.accept_set, s, me), { ...v, set: setName(g) }) : pick(lines.accept, s, me);
  } else {
    // The part of its valuation that weighs most against the deal decides what it says.
    const loss = u.losesMine.find((x) => x.full) ?? u.losesMine.find((x) => x.near) ?? u.losesMine[0];
    const against: [Story, number][] = [
      [u.completesTheirs.length ? "your_set" : "your_near", u.theirSets],
      [loss?.full ? "my_set" : loss?.near ? "near_set" : "keep_set", loss ? u.mySets : 0],
      ["reserve", u.reserve],
      ["price", u.base + u.cash + u.interest],
    ];
    const [story, worst] = against.reduce((a, b) => (b[1] < a[1] ? b : a));
    let key: string = worst < 0 ? story : "small";
    if (key === "price" && u.cash < 0 && !gives.length) key = "price_pay";
    if (verdict === "decline" && u.total > thr) key = "cannot"; // it wanted the deal, but the engine would not let it pay
    const g = story === "your_set" ? u.completesTheirs[0] : story === "your_near" ? u.helpsTheirs[0] : loss?.g;
    const set = g !== undefined ? setName(g) : "";
    if (verdict === "counter") {
      const c = (action as Extract<Action, { type: "CounterTrade" }>).offer; // the bot proposes it
      const toMe = c.take_cash - c.give_cash;
      const cash = fl(Math.abs(toMe));
      const close = toMe > 0 ? lines.pay_me : toMe < 0 ? lines.pay_you : lines.swap;
      line = fill(pick(lines["counter_" + key] ?? lines.counter_price, s, me), { ...v, set }) + " " + fill(pick(close, s, me), { cash });
    } else line = fill(pick(lines[key], s, me), { ...v, set });
  }
  const parts = [`property values ${signed(u.base)}`, `its sets ${signed(u.mySets)}`,
    `${their} sets (counted against it at 80%) ${signed(u.theirSets)}`, `cash ${signed(u.cash)}`];
  if (u.interest) parts.push(`mortgage interest ${signed(u.interest)}`);
  if (u.reserve) parts.push(`cash reserve penalty ${signed(u.reserve)} (it keeps about ${fl(Math.round(buffer))} for rent)`);
  let details = `By its valuation: ${parts.join(", ")}. In all ${signed(u.total)}; it takes a deal only above `
    + `${signed(thr)} (5% of what changes hands, at least 10 fl).`;
  if (verdict === "counter") {
    const c = (action as Extract<Action, { type: "CounterTrade" }>).offer;
    const base = mirrored(offer);
    const before = base.proposer === me ? base.take_cash - base.give_cash : base.give_cash - base.take_cash;
    const after = c.take_cash - c.give_cash;
    details += ` Its counter changes the cash from ${signed(before)} to ${signed(after)} for it: about halfway between the least it`
      + ` would take and the most it reckons you would still accept (both by its own valuation).`;
  } else if (verdict === "decline") {
    details += u.total > thr ? " It would accept, but it cannot pay the cash and mortgage interest of this deal."
      : kind === "heuristic_notrade" ? " It never makes counteroffers."
      : !countersLeft ? " No counteroffers are left in this negotiation."
      : " No price works for both sides by its valuation, so it does not counter.";
  }
  return { line, details };
}
