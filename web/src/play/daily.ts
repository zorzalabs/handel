// The daily challenge: one game per day, the same for everyone. Day 1 is DAILY_START (UTC); the
// seed and your seat come from the day's number alone, and the table is always you, the RL agent
// and two heuristic bots.
import type { Seat } from "./game.js";

/** Daily #1: Dec 17, 2026 (UTC), the day the play page went live. Never change it: every daily's
 * game, and every shared ?daily= link, depends on it. */
export const DAILY_START = Date.UTC(2026, 11, 17);
const DAY = 86_400_000;

/** The daily number for a moment in time (UTC days since DAILY_START, from 1). */
export function dailyNumber(now: number = Date.now()): number {
  return Math.floor((now - DAILY_START) / DAY) + 1;
}

/** The UTC date of daily `n`, as YYYY-MM-DD. */
export function dailyDate(n: number): string {
  return new Date(DAILY_START + (n - 1) * DAY).toISOString().slice(0, 10);
}

/** FNV-1a, 32 bits: a small, stable hash so every browser derives the same seed. */
function fnv1a(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

export function dailySeed(n: number): number {
  return fnv1a(`handel-daily-${n}`) >>> 1;
}

/** The table of daily `n`: you sit in seat (n - 1) mod 4, the RL agent and two heuristic bots in the others. */
export function dailySeats(n: number): Seat[] {
  const others: Seat[] = [{ kind: "rl", name: "RL agent" }, { kind: "heuristic", name: "Heuristic 1" }, { kind: "heuristic", name: "Heuristic 2" }];
  const seats = [...others];
  seats.splice((((n - 1) % 4) + 4) % 4, 0, { kind: "human", name: "You" });
  return seats;
}
