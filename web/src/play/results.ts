// The end of a game: the result in words, the text to share, and local win/loss stats.
import { netWorth } from "../engine/rules.js";
import type { PlayGame, Seat, SeatKind } from "./game.js";

export interface Standing { seat: number; name: string; kind: SeatKind; worth: number; cash: number; properties: number; out: number | null }

export interface GameSummary {
  won: boolean;
  rounds: number; // rounds played
  reason: "bankruptcy" | "turn_cap" | string;
  winner: number;
  standings: Standing[]; // best first: the winner, then by net worth, the bankrupt last (latest out first)
  daily: number | null;
}

export function summarize(g: PlayGame, daily: number | null): GameSummary {
  const s = g.state;
  const outOrder = s.bankrupt_order;
  const standings = g.seats.map((seat, p): Standing => ({
    seat: p, name: seat.name, kind: seat.kind, worth: netWorth(s, p), cash: s.players[p].cash,
    properties: s.owner.filter((o) => o === p).length, out: outOrder.includes(p) ? outOrder.indexOf(p) + 1 : null,
  }));
  standings.sort((a, b) => (a.seat === s.winner ? -1 : b.seat === s.winner ? 1
    : (a.out === null) !== (b.out === null) ? (a.out === null ? -1 : 1)
    : a.out !== null && b.out !== null ? b.out - a.out : b.worth - a.worth));
  // At the turn limit the round counter has already moved past the last round played.
  const rounds = s.end_reason === "turn_cap" ? s.round : s.round + 1;
  return { won: s.winner === g.human, rounds, reason: s.end_reason, winner: s.winner, standings, daily };
}

/** Who you played: "Handel's RL agent" when it was at the table, else the bots (and any LLM seats by name). */
function opponentsPhrase(seats: Seat[]): string {
  const rl = seats.filter((x) => x.kind === "rl").length;
  const llms = [...new Set(seats.filter((x) => x.kind === "llm").map((x) => llmLabel(x)))];
  if (llms.length) {
    const parts = [...(rl ? [rl === 1 ? "Handel's RL agent" : `${rl} copies of Handel's RL agent`] : []), ...llms];
    return parts.length > 1 ? `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}` : parts[0];
  }
  const bots = seats.filter((x) => x.kind !== "rl" && x.kind !== "human").length;
  if (rl) return rl === 1 ? "Handel's RL agent" : `${rl} copies of Handel's RL agent`;
  return bots === 1 ? "a Handel bot" : `${bots} Handel bots`;
}

/** "I beat Handel's RL agent in 58 rounds (Daily #3)". */
export function shareText(sum: GameSummary, seats: Seat[]): string {
  const who = opponentsPhrase(seats);
  const tag = sum.daily ? ` (Daily #${sum.daily})` : "";
  const how = sum.reason === "turn_cap" ? `on net worth after ${sum.rounds} rounds` : `in ${sum.rounds} rounds`;
  if (sum.won) return `I beat ${who} ${how}${tag}`;
  const first = sum.standings[0];
  const winner = first.kind === "rl" ? "Handel's RL agent" : first.kind === "llm" ? first.name : `a Handel bot (${first.name})`;
  return `${winner.charAt(0).toUpperCase() + winner.slice(1)} beat me ${how}${tag}`;
}

/** A seat in a link or in the setup dialog: its kind, or "llm:<model id>". */
export const seatToken = (x: Seat): string => (x.kind === "llm" ? `llm:${x.model}` : x.kind);

/** The link that opens exactly this game (with LLM seats it opens the page with ?llm=1). */
export function shareLink(base: string, seed: number, seats: Seat[], daily: number | null): string {
  if (daily) return `${base}?daily=${daily}`;
  const llm = seats.some((x) => x.kind === "llm");
  const tokens = seats.map((x) => (x.kind === "human" ? "you" : llm ? encodeURIComponent(seatToken(x)).replaceAll("%2F", "/").replaceAll("%3A", ":") : x.kind));
  return `${base}?seed=${seed}&seats=${tokens.join(",")}` + (llm ? "&llm=1" : "");
}

/** An LLM seat's model by name ("Claude Haiku 5.5"): the LLM code, loaded only with ?llm=1, sets the names. */
let modelName = (id: string): string => id.split("/").pop() || id;
export function useModelNames(f: (id: string) => string): void { modelName = f; }
const llmLabel = (x: Seat): string => modelName(x.model ?? "");

// --- local stats ----------------------------------------------------------------------------------

export interface Record_ { games: number; wins: number; losses: number; bestRounds: number | null }
export interface Stats { v: 1; tables: Record<string, Record_>; daily: Record<string, { won: boolean; rounds: number }> }

export const emptyStats = (): Stats => ({ v: 1, tables: {}, daily: {} });

const LABELS: Record<string, string> = { rl: "RL agent", heuristic: "heuristic", heuristic_notrade: "heuristic, no trades",
  always_buy: "always buys", random: "random" };

/** The opponent set as a key and a label, e.g. "RL agent + 2 × heuristic" (seat order does not matter). */
export function tableKey(seats: Seat[]): string {
  const counts = new Map<string, number>();
  const key = (x: Seat) => (x.kind === "llm" ? `llm:${llmLabel(x)}` : x.kind);
  for (const x of seats) if (x.kind !== "human") counts.set(key(x), (counts.get(key(x)) ?? 0) + 1);
  const llms = [...counts.keys()].filter((k) => k.startsWith("llm:")).sort();
  const order = ["rl", ...llms, "heuristic", "heuristic_notrade", "always_buy", "random"];
  const label = (k: string) => LABELS[k] ?? k.slice(4);
  return order.filter((k) => counts.has(k)).map((k) => (counts.get(k)! > 1 ? `${counts.get(k)} × ${label(k)}` : label(k))).join(" + ");
}

/** Add a finished game to the stats (returns a new object). */
export function record(stats: Stats, seats: Seat[], sum: GameSummary): Stats {
  const key = tableKey(seats);
  const r = stats.tables[key] ?? { games: 0, wins: 0, losses: 0, bestRounds: null };
  const next: Record_ = { games: r.games + 1, wins: r.wins + Number(sum.won), losses: r.losses + Number(!sum.won),
    bestRounds: sum.won ? Math.min(r.bestRounds ?? Infinity, sum.rounds) : r.bestRounds };
  const daily = { ...stats.daily };
  if (sum.daily && !daily[sum.daily]) daily[sum.daily] = { won: sum.won, rounds: sum.rounds }; // the first try counts
  return { v: 1, tables: { ...stats.tables, [key]: next }, daily };
}

export function parseStats(raw: string | null): Stats {
  try {
    const d = raw ? JSON.parse(raw) : null;
    return d && d.v === 1 && d.tables && d.daily ? d : emptyStats();
  } catch { return emptyStats(); }
}
