// Turning an LLM's JSON reply into engine actions: a port of handel/llm/parsing.py.
//
// Every function throws ReplyError with a message meant to be shown to the model on its retry (the same
// words as in Python). Legality against the game state is checked by the agent with the engine's
// `validate`; this module only handles shape and name resolution.
import { PAY_JAIL_FINE, ROLL_FOR_DOUBLES, USE_JAIL_CARD, tradeOffer, type Action, type TradeOffer } from "../engine/actions.js";
import { BOARD, PROPERTY_POSITIONS } from "../engine/board.js";
import { pyRepr, pySlice, pyStr, pyStrRepr, pyStrip } from "./pyfmt.js";

export class ReplyError extends Error {}

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);

/** End of the JSON object that starts at `text[start]` ("{"), or -1 if it never closes. */
function objectEnd(text: string, start: number): number {
  let depth = 0, inStr = false;
  for (let i = start; i < text.length; i++) {
    const c = text[i];
    if (inStr) {
      if (c === "\\") i++;
      else if (c === '"') inStr = false;
    } else if (c === '"') inStr = true;
    else if (c === "{" || c === "[") depth++;
    else if (c === "}" || c === "]") { if (--depth === 0) return i + 1; }
  }
  return -1;
}

/** Find the first JSON object in `text` (tolerates code fences and surrounding prose). */
export function extractJson(text: string): Obj {
  if (!text || !pyStrip(text)) throw new ReplyError("the reply was empty");
  const candidates = [...text.matchAll(/```(?:json)?\s*([\s\S]*?)```/g)].map((m) => m[1]).concat([text]);
  for (let cand of candidates) {
    cand = pyStrip(cand);
    let start = cand.indexOf("{");
    while (start !== -1) {
      const end = objectEnd(cand, start);
      if (end > 0) {
        try {
          const obj = JSON.parse(cand.slice(start, end));
          if (isObj(obj)) return obj;
        } catch { /* not JSON from here: try the next "{" */ }
      }
      start = cand.indexOf("{", start + 1);
    }
  }
  throw new ReplyError("no valid JSON object found in the reply");
}

/** Python's casefold for the names used here, plus the steps of `_norm`. */
export function norm(name: string): string {
  const n = name.replaceAll("ł", "l").replaceAll("Ł", "L").normalize("NFKD").replace(/\p{M}/gu, "");
  return n.toLowerCase().replaceAll("ß", "ss").replace(/[^a-z0-9]+/g, " ").trim();
}

const BY_NAME = new Map(PROPERTY_POSITIONS.map((p) => [norm(BOARD[p].name), p]));

/** Accept 12, "12", "#12", "Groningen", "groningen (#12)", "Lodz"... */
export function resolveProperty(ref: unknown): number {
  if (typeof ref === "boolean") throw new ReplyError(`${pyRepr(ref)} is not a property`);
  let pos: number;
  if (typeof ref === "number" && Number.isInteger(ref)) pos = ref;
  else if (typeof ref === "string") {
    const m = /#\s*(\d+)/.exec(ref);
    if (m) pos = Number(m[1]);
    else if (/^\d+$/.test(pyStrip(ref))) pos = Number(pyStrip(ref));
    else {
      const key = norm(ref);
      if (!BY_NAME.has(key)) throw new ReplyError(`unknown property ${pyStrRepr(ref)}`);
      pos = BY_NAME.get(key)!;
    }
  } else throw new ReplyError(`${pyRepr(ref)} is not a property reference`);
  if (!PROPERTY_POSITIONS.includes(pos)) throw new ReplyError(`#${pos} is not a property`);
  return pos;
}

export function resolvePlayer(ref: unknown, numPlayers: number): number {
  if (typeof ref === "boolean") throw new ReplyError(`${pyRepr(ref)} is not a player`);
  let p: number;
  if (typeof ref === "number" && Number.isInteger(ref)) p = ref;
  else if (typeof ref === "string") {
    const m = /^\s*(?:p|player)?\s*(\d+)\s*$/i.exec(ref);
    if (!m) throw new ReplyError(`unknown player ${pyStrRepr(ref)}; use P0, P1, ...`);
    p = Number(m[1]);
  } else throw new ReplyError(`${pyRepr(ref)} is not a player reference`);
  if (!(p >= 0 && p < numPlayers)) throw new ReplyError(`there is no player P${p}`);
  return p;
}

const sortedRepr = (keys: string[]) => pyRepr([...keys].sort());

function choice(obj: Obj, allowed: Record<string, Action>): Action {
  const raw = obj.action;
  if (typeof raw !== "string") throw new ReplyError(`missing "action"; use one of ${sortedRepr(Object.keys(allowed))}`);
  const key = pyStrip(raw).toLowerCase().replaceAll(" ", "_").replaceAll("-", "_");
  if (!(key in allowed)) throw new ReplyError(`"action" must be one of ${sortedRepr(Object.keys(allowed))}, got ${pyStrRepr(raw)}`);
  return allowed[key];
}

export const parseBuy = (obj: Obj, pos: number): Action => choice(obj, { buy: { type: "Buy", pos }, decline: { type: "DeclineBuy", pos } });

export const parseJail = (obj: Obj): Action => choice(obj, { pay_fine: PAY_JAIL_FINE, use_card: USE_JAIL_CARD, roll: ROLL_FOR_DOUBLES });

function message(v: unknown, limit = 500): string {
  if (v === null || v === undefined) return "";
  return pySlice(pyStrip(pyStr(v)), limit);
}

/** A list of up to 3 short promise strings (a single string is accepted too). */
export function parsePromises(v: unknown): string[] {
  if (v === null || v === undefined || v === "" || (Array.isArray(v) && !v.length)) return [];
  if (typeof v === "string") v = [v];
  if (!Array.isArray(v) || !v.every((x) => typeof x === "string")) throw new ReplyError('"promises" must be a list of short strings');
  const items = (v as string[]).filter((x) => pyStrip(x)).map((x) => pySlice(pyStrip(x), 200));
  if (items.length > 3) throw new ReplyError("at most 3 promises per offer");
  return items;
}

/** ["accept" | "reject" | "counter", message]; the counter body is parsed by the agent. */
export function parseResponse(obj: Obj, canCounter = false): [string, string] {
  const raw = obj.action;
  const key = typeof raw === "string" ? pyStrip(raw).toLowerCase() : null;
  const allowed = canCounter ? ["accept", "reject", "counter"] : ["accept", "reject"];
  if (key === null || !allowed.includes(key)) {
    if (key === "counter") throw new ReplyError("no counteroffers are left in this negotiation; accept or reject");
    throw new ReplyError('"action" must be ' + allowed.map((a) => `"${a}"`).join(" or "));
  }
  return [key, message(obj.message)];
}

const MANAGE_TYPES: Record<string, Action["type"]> = { build: "Build", sell_building: "SellBuilding", mortgage: "Mortgage", unmortgage: "Unmortgage" };

export function parseActionList(obj: Obj, allowed: readonly string[]): Action[] {
  const raw = "actions" in obj ? obj.actions : [];
  if (raw === null) return [];
  if (!Array.isArray(raw)) throw new ReplyError('"actions" must be a list');
  return raw.map((item, k) => {
    const i = k + 1;
    if (!isObj(item)) throw new ReplyError(`actions[${i}] must be an object like {"type": "build", "property": "Emmen"}`);
    const t = typeof item.type === "string" ? pyStrip(item.type).toLowerCase() : item.type;
    if (typeof t !== "string" || !allowed.includes(t)) {
      throw new ReplyError(`actions[${i}]: type must be one of ${pyRepr([...allowed])}, got ${pyRepr(item.type)}`);
    }
    let pos: number;
    try { pos = resolveProperty(item.property); } catch (e) {
      if (e instanceof ReplyError) throw new ReplyError(`actions[${i}]: ${e.message}`);
      throw e;
    }
    return { type: MANAGE_TYPES[t], pos } as Action;
  });
}

function cash(v: unknown, where: string): number {
  if (v === null || v === undefined) return 0;
  if (typeof v !== "number" || !Number.isInteger(v) || v < 0) throw new ReplyError(`${where} cash must be a non-negative whole number`);
  return v;
}

function props(v: unknown, where: string): number[] {
  if (v === null || v === undefined) return [];
  if (!Array.isArray(v)) throw new ReplyError(`${where} properties must be a list`);
  try { return v.map(resolveProperty); } catch (e) {
    if (e instanceof ReplyError) throw new ReplyError(`${where}: ${e.message}`);
    throw e;
  }
}

/** Python's truthiness for a JSON value. */
export const truthy = (v: unknown): boolean => !(v === null || v === undefined || v === false || v === 0 || v === ""
  || (Array.isArray(v) && !v.length) || (isObj(v) && !Object.keys(v).length));

/** {"to": "P2", "give": {...}, "receive": {...}, "message": "..."} or null. */
export function parseTrade(raw: unknown, me: number, numPlayers: number): TradeOffer | null {
  if (raw === null || raw === undefined || raw === false || (isObj(raw) && !Object.keys(raw).length)) return null;
  if (!isObj(raw)) throw new ReplyError('"trade" must be an object or null');
  const to = resolvePlayer(raw.to, numPlayers);
  const give = truthy(raw.give) ? raw.give : {};
  const recv = truthy(raw.receive) ? raw.receive : {};
  if (!isObj(give) || !isObj(recv)) throw new ReplyError('"give" and "receive" must be objects with "properties" and "cash"');
  const gp = props(give.properties, "give"), rp = props(recv.properties, "receive");
  const net = cash(give.cash, "give") - cash(recv.cash, "receive");
  return tradeOffer({ proposer: me, responder: to, give_props: gp, take_props: rp, give_cash: Math.max(net, 0),
    take_cash: Math.max(-net, 0), message: message(raw.message), promises: parsePromises(raw.promises) });
}

export function describeAction(a: Action): string {
  const pos = "pos" in a ? a.pos : undefined;
  return typeof pos === "number" && pos >= 0 && pos < 40 ? `${a.type} ${BOARD[pos].name} (#${pos})` : a.type;
}
