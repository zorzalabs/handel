// The text an LLM player sees: a port of handel/llm/observation.py, character for character
// (web/parity/llm-parity.mjs checks every prompt against Python's).
//
// The system prompt (rules + static board reference) is identical for every seat and every decision of
// a game, so providers can cache it. Everything that changes lives in the per-decision user prompt: a
// state summary, the player's own recent history and recent public trades, then the decision itself,
// a machine-readable OPTIONS line and the reply format.
import { tradeOffer, type TradeOffer } from "../engine/actions.js";
import { BOARD, GROUP_MEMBERS, GROUPS, Kind, STATION_GROUP, UTILITY_GROUP } from "../engine/board.js";
import { netWorth, rentFor } from "../engine/rules.js";
import { BANK, type GameEvent, type GameState } from "../engine/state.js";
import { pyJson, pyTitle } from "./pyfmt.js";

const RULES = `You are playing HANDEL, a property-trading board game on a 40-space circuit of Polish and Dutch cities. Money is in florins (fl). Players are named P0, P1, ...

RULES
- Each turn you roll two dice and move. Passing or landing on Start pays 200 fl.
  Rolling doubles lets you roll again; a third double in one turn sends you to the Areszt (jail).
- Landing on an unowned property: you may buy it at its price. If you decline, it stays unowned.
- Landing on someone else's property: you pay rent. Unimproved streets pay double rent if the
  owner holds the whole color group. Stations pay more the more stations the owner holds;
  utilities pay a multiple of the dice roll. Mortgaged properties pay no rent.
- Houses: own a whole color group (none mortgaged) to build. Build evenly (a street may have at
  most one more house than any other street of its group). The 5th building is a hotel.
  Buildings sell back at half price. The bank has 32 houses and 12 hotels.
- Mortgage: receive half the price; no rent while mortgaged; lifting it costs the mortgage value
  plus 10%. A group with buildings cannot be mortgaged. Receiving a mortgaged property in a
  trade costs the receiver 10% of its mortgage value.
- Jail: pay 50 fl, use a get-out-of-jail card, or try to roll doubles. After a third failed
  roll you pay 50 fl and move. You still collect rent while in jail.
- Kans and Skarbiec spaces draw cards (move, pay, collect, jail, repairs).
- If you owe more than your cash, you must sell buildings and mortgage until you can pay;
  if even that is not enough you go bankrupt and are out.
- Trades: on your turn, after moving, you may propose one trade to one opponent:
  properties and/or cash in either direction, with a short message and optional promises.
  The other player may accept, reject, or make a counteroffer, which goes back to you; you
  may then accept, reject or counter again. A negotiation allows at most {max_counters}
  counteroffers in total; after that the player facing the latest offer must accept or
  reject it. Accepted trades are binding and executed immediately. Messages and promises
  (e.g. "I will not build on Polder for 5 rounds") are NOT binding: nothing enforces them.
  Every player sees all trade messages and promises, so your reputation is public.
- The game ends when one player is left, or after {max_rounds} rounds; then the highest net
  worth wins (cash + property prices, minus mortgage payoffs, + buildings at cost).
- Your goal is to WIN: be the last player standing or have the highest net worth.

REPLYING
Reply with ONE JSON object and nothing else, in the format the question asks for.
You may include a short "reasoning" string (at most two sentences) in the object.
Refer to properties by name or by their # number.`;

const SPECIAL: Partial<Record<Kind, string>> = {
  [Kind.START]: "collect 200 when passing",
  [Kind.KANS]: "draw a Kans card",
  [Kind.SKARBIEC]: "draw a Skarbiec card",
  [Kind.JAIL]: "jail / just visiting",
  [Kind.REST]: "free rest",
  [Kind.GO_TO_JAIL]: "go to jail",
};

export function boardReference(): string {
  const lines = ["BOARD (# name, group, price, house cost, rent by buildings 0/1/2/3/4/hotel)"];
  for (const sp of BOARD) {
    if (sp.kind === Kind.STREET) {
      lines.push(`#${sp.index} ${sp.name} [${GROUPS[sp.group].name}] price ${sp.price}, house ${sp.houseCost}, rent ${sp.rents.join("/")}`);
    } else if (sp.kind === Kind.STATION) {
      lines.push(`#${sp.index} ${sp.name} [station] price ${sp.price}, rent ${sp.rents.join("/")} for 1/2/3/4 stations owned`);
    } else if (sp.kind === Kind.UTILITY) {
      lines.push(`#${sp.index} ${sp.name} [utility] price ${sp.price}, rent ${sp.rents[0]}x dice (one utility) or ${sp.rents[1]}x dice (both)`);
    } else if (sp.kind === Kind.TAX) {
      lines.push(`#${sp.index} ${sp.name}: tax ${sp.tax}`);
    } else {
      lines.push(`#${sp.index} ${sp.name}: ${SPECIAL[sp.kind]}`);
    }
  }
  return lines.join("\n");
}

export function systemPrompt(maxRounds: number, maxCounters = 3): string {
  return RULES.replace("{max_rounds}", String(maxRounds)).replace("{max_counters}", String(maxCounters)) + "\n\n" + boardReference();
}

// --- dynamic state ------------------------------------------------------------------------------

export const pname = (p: number): string => (p === BANK ? "bank" : `P${p}`);
export const plabel = (pos: number): string => `${BOARD[pos].name} (#${pos})`;

function propStatus(s: GameState, pos: number): string {
  const o = s.owner[pos];
  if (o === BANK) return `${plabel(pos)}: unowned`;
  const parts = [`${plabel(pos)}: ${pname(o)}`];
  const h = s.houses[pos];
  if (h === 5) parts.push("hotel");
  else if (h) parts.push(`${h} house${h > 1 ? "s" : ""}`);
  if (s.mortgaged[pos]) parts.push("mortgaged");
  else if (BOARD[pos].kind === Kind.UTILITY) {
    const n = GROUP_MEMBERS[UTILITY_GROUP].filter((q) => s.owner[q] === o).length;
    parts.push(`rent ${BOARD[pos].rents[n - 1]}x dice`);
  } else parts.push(`rent ${rentFor(s, pos)}`);
  return parts.join(", ");
}

export function stateSummary(s: GameState, me: number): string {
  const lines = [`ROUND ${s.round + 1} of ${s.config.max_rounds}. You are P${me}. `
    + `Bank supply: ${s.houses_left} houses, ${s.hotels_left} hotels.`];
  lines.push("PLAYERS");
  for (const pl of s.players) {
    const who = `P${pl.seat}` + (pl.seat === me ? " (you)" : "");
    if (pl.bankrupt) { lines.push(`- ${who}: bankrupt`); continue; }
    const jail = pl.in_jail ? `, in jail (failed rolls: ${pl.jail_turns})` : "";
    const cards = pl.jail_cards.length ? `, ${pl.jail_cards.length} get-out-of-jail card(s)` : "";
    lines.push(`- ${who}: cash ${pl.cash}, net worth ${netWorth(s, pl.seat)}, at ${plabel(pl.pos)}${jail}${cards}`);
  }
  lines.push("PROPERTIES BY GROUP");
  for (const g of GROUPS) {
    const head = g.id < STATION_GROUP ? g.name : g.id === STATION_GROUP ? "Stations" : "Utilities";
    lines.push(`- ${head}: ` + GROUP_MEMBERS[g.id].map((p) => propStatus(s, p)).join(" | "));
  }
  return lines.join("\n");
}

export function describeOffer(o: TradeOffer, viewer: number | null = null): string {
  const side = (props: readonly number[], cash: number) => {
    const items = [...props.map(plabel), ...(cash ? [`${cash} fl`] : [])];
    return items.length ? items.join(", ") : "nothing";
  };
  const a = viewer === o.proposer ? "you" : pname(o.proposer);
  const b = viewer === o.responder ? "you" : pname(o.responder);
  return `${a} give${a !== "you" ? "s" : ""} ${side(o.give_props, o.give_cash)} to ${b} in exchange for ${side(o.take_props, o.take_cash)}`;
}

const who = (p: number, viewer: number): string => (p === viewer ? "you" : pname(p));

/** ' Message from P1: "..." Promises (not binding): "..."; "..."' (empty if neither). */
export function offerNotes(o: TradeOffer, viewer: number): string {
  let out = "";
  if (o.message) out += ` Message from ${who(o.proposer, viewer)}: "${o.message}"`;
  if (o.promises.length) out += " Promises (not binding): " + o.promises.map((x) => `"${x}"`).join("; ");
  return out;
}

const sortedGroups = (props: Iterable<number>): number[] => [...new Set([...props].map((q) => BOARD[q].group))].sort((a, b) => a - b);

/** Neutral facts about color sets and stations the offer would change, for both sides. */
export function offerEffects(s: GameState, o: TradeOffer, viewer: number): string {
  const facts: string[] = [];
  for (const player of [o.proposer, o.responder]) {
    const [lose, gain] = player === o.proposer ? [new Set(o.give_props), new Set(o.take_props)] : [new Set(o.take_props), new Set(o.give_props)];
    const before = new Set(s.owner.map((x, q) => (x === player ? q : -1)).filter((q) => q >= 0));
    const after = new Set([...before].filter((q) => !lose.has(q)));
    for (const q of gain) after.add(q);
    const w = who(player, viewer);
    for (const g of sortedGroups([...lose, ...gain])) {
      const members = GROUP_MEMBERS[g];
      const had = members.filter((q) => before.has(q)).length;
      const has = members.filter((q) => after.has(q)).length;
      if (g < STATION_GROUP) {
        if (has === members.length && members.length > had) facts.push(`${w} would complete the ${GROUPS[g].name} set and could build on it`);
        else if (had === members.length && members.length > has) {
          facts.push(`${w} would break up ${w === "you" ? "your" : "their"} complete ${GROUPS[g].name} set`);
        }
      } else if (g === STATION_GROUP && has !== had) {
        facts.push(`${w} would own ${has} station${has !== 1 ? "s" : ""} (rent ${has ? BOARD[members[0]].rents[has - 1] : 0} each)`);
      }
    }
  }
  return facts.length ? facts.join("; ") + "." : "No color set is completed or broken up.";
}

function offerFromDict(d: Record<string, unknown>): TradeOffer {
  return tradeOffer({ proposer: d.proposer as number, responder: d.responder as number, give_props: d.give_props as number[],
    take_props: d.take_props as number[], give_cash: d.give_cash as number, take_cash: d.take_cash as number,
    message: (d.message as string) ?? "", promises: (d.promises as string[]) ?? [] });
}

/** One line describing a logged event from `me`'s perspective, or null to skip. */
export function formatEvent(e: GameEvent, me: number): string | null {
  const ev = e.ev as string;
  const p = e.p as number;
  const r = `R${(e.round as number) + 1}`;
  const tid = e.tid ?? "?";
  if (ev === "trade_proposed" || ev === "trade_countered") { // each step only for the two parties
    const o = offerFromDict(e.offer as Record<string, unknown>);
    if (me !== o.proposer && me !== o.responder) return null;
    const verb = ev === "trade_proposed" ? "proposed" : "countered";
    return `${r} [trade #${tid}] ${who(p, me)} ${verb}: ${describeOffer(o, me)}.${offerNotes(o, me)}`;
  }
  if (ev === "trade_accepted" || ev === "trade_rejected") {
    const o = offerFromDict(e.offer as Record<string, unknown>);
    const verb = ev === "trade_accepted" ? "ACCEPTED" : "rejected";
    const reply = e.message ? ` Reply: "${e.message}"` : "";
    if (me === o.proposer || me === o.responder) return `${r} [trade #${tid}] ${who(p, me)} ${verb} the latest offer.${reply}`;
    const n = (e.counters as number) ?? 0;
    const after = n ? ` after ${n} counteroffer${n !== 1 ? "s" : ""}` : "";
    return `${r} [trade #${tid}] ${pname(p)} ${verb}${after}: ${describeOffer(o, me)}.${offerNotes(o, me)}${reply}`;
  }
  if (ev === "bankrupt") return `${r} ${pname(p)} went bankrupt (to ${pname(e.creditor as number)})`;
  if (p !== me && !(ev === "pay" && e.to === me)) return null;
  switch (ev) {
    case "buy": return `${r} you bought ${plabel(e.pos as number)} for ${e.price}`;
    case "pay": {
      const pos = (e.pos as number | undefined) ?? -1;
      const where = pos >= 0 ? ` for ${plabel(pos)}` : "";
      if (p === me) return `${r} you paid ${e.amount} to ${pname(e.to as number)} (${e.reason}${where})`;
      return `${r} you received ${e.amount} from ${pname(p)} (${e.reason}${where})`;
    }
    case "card": return `${r} you drew a ${pyTitle(e.deck as string)} card: ${e.text}`;
    case "jailed": return `${r} you were sent to jail`;
    case "build": return `${r} you built on ${plabel(e.pos as number)} (now ${e.level})`;
    case "sell_building": return `${r} you sold a building on ${plabel(e.pos as number)} for ${e.amount}`;
    case "mortgage": return `${r} you mortgaged ${plabel(e.pos as number)} for ${e.amount}`;
    case "unmortgage": return `${r} you lifted the mortgage on ${plabel(e.pos as number)} for ${e.amount}`;
    default: return null;
  }
}

export function history(s: GameState, me: number, ownEvents = 12, trades = 10): string {
  if (!s.log || !s.log.length) return "";
  const own: string[] = [];
  const pub: string[] = [];
  for (const e of s.log) {
    const line = formatEvent(e, me);
    if (line === null) continue;
    if ((e.ev as string).startsWith("trade") || e.ev === "bankrupt") pub.push(line);
    else own.push(line);
  }
  const out: string[] = [];
  const last = (xs: string[], n: number) => (n > 0 ? xs.slice(-n) : xs.slice(0, Math.max(0, xs.length + n))); // Python's xs[-n:]
  if (own.length) out.push("YOUR RECENT HISTORY\n" + last(own, ownEvents).map((x) => `- ${x}`).join("\n"));
  if (pub.length) out.push("RECENT NEGOTIATIONS AND BANKRUPTCIES\n" + last(pub, trades).map((x) => `- ${x}`).join("\n"));
  return out.join("\n");
}

export function decisionPrompt(s: GameState, me: number, kind: string, question: string, options: unknown[], reply: string,
  historyEvents = 12): string {
  const parts = [stateSummary(s, me)];
  const h = history(s, me, historyEvents);
  if (h) parts.push(h);
  parts.push(`DECISION: ${kind}`, question, "OPTIONS: " + pyJson(options), "REPLY FORMAT: " + reply);
  return parts.join("\n\n");
}
