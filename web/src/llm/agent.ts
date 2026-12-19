// An LLM player: a port of handel/llm/agent.py. It asks a language model at real decision points, with
// the same prompts, reply formats, validation and retry as the Python agent, so a model plays the same
// way in the browser as in the benchmark (web/parity/llm-parity.mjs checks it on recorded games).
//
// Decision points: buy, jail, manage (at most once per turn, plus once more after an accepted trade:
// an ordered list of build / sell / mortgage / unmortgage actions plus at most one trade proposal),
// raise_funds (an ordered liquidation plan) and respond (accept, reject or counter the offer on the
// table, seeing the whole negotiation). Multi-action replies are checked by replaying them on a copy of
// the state, so the plan then fed to the engine step by step is legal. An invalid reply gets exactly
// one retry with the error message; if the retry fails too, the agent plays the safe default.
//
// One addition for the browser: with a `fallback` agent (the play page uses the heuristic bot), a call
// that fails (network, timeout, HTTP error, a refused key, the game's spending cap) hands that decision
// to the fallback instead of the safe default, and the decision's note says so.
import { END_TURN, REJECT_TRADE, ROLL_FOR_DOUBLES, type Action } from "../engine/actions.js";
import { BOARD, GROUP_MEMBERS, GROUPS, STATION_GROUP, UTILITY_GROUP } from "../engine/board.js";
import { apply, legalActions, owned, validate } from "../engine/rules.js";
import type { Agent } from "../engine/runner.js";
import { BANK, Phase, type GameState } from "../engine/state.js";
import { raiseFundsAction } from "../bots/simple.js";
import type { TradeOffer } from "../engine/actions.js";
import { LLMError, LLMFatalError, type ChatMessage, type Completion, type LLMClient } from "./client.js";
import { describeAction, extractJson, parseActionList, parseBuy, parseJail, parseResponse, parseTrade, ReplyError } from "./parsing.js";
import { decisionPrompt, describeOffer, offerEffects, offerNotes, plabel, pname, systemPrompt } from "./prompts.js";
import { pyRepr, pySlice } from "./pyfmt.js";

const TYPE_NAME: Partial<Record<Action["type"], string>> = { Build: "build", SellBuilding: "sell_building", Mortgage: "mortgage", Unmortgage: "unmortgage" };

export const MANAGE_REPLY = '{"actions": [{"type": "build", "property": "Emmen"}, ...], '
  + '"trade": null OR {"to": "P2", "give": {"properties": ["..."], "cash": 0}, '
  + '"receive": {"properties": ["..."], "cash": 0}, "message": "short note to them", '
  + '"promises": ["optional, at most 3, not binding"]}, '
  + '"reasoning": "..."}  (use an empty actions list to do nothing)';
export const RESPOND_REPLY = '{"action": "accept" or "reject" or "counter", "message": "optional short note, seen by all", '
  + '"counter": null OR {"give": {"properties": ["..."], "cash": 0}, '
  + '"receive": {"properties": ["..."], "cash": 0}, "promises": ["optional, not binding"]}, '
  + '"reasoning": "..."}  ("give" is what YOU would hand over in your counteroffer)';

/** Conservative fallback (handel/bots/base.py `safe_default`): never spends money voluntarily. */
export function safeDefault(s: GameState, player: number, legal: Action[]): Action {
  switch (s.phase) {
    case Phase.BUY: return legal.find((a) => a.type === "DeclineBuy")!;
    case Phase.JAIL: return ROLL_FOR_DOUBLES;
    case Phase.MANAGE: return END_TURN;
    case Phase.TRADE_RESPONSE: return REJECT_TRADE;
    case Phase.RAISE_FUNDS: return raiseFundsAction(s, player, legal.filter((a) => a.type === "Mortgage" || a.type === "SellBuilding"));
    default: return legal[0];
  }
}

/** True if some color group is split between me and opponents with none left unowned. */
export function tradeOpportunity(s: GameState, me: number): boolean {
  for (let g = 0; g < STATION_GROUP; g++) {
    const owners = new Set(GROUP_MEMBERS[g].map((p) => s.owner[p]));
    if (owners.has(me) && !owners.has(BANK) && owners.size > 1) return true;
  }
  return false;
}

const groupName = (g: number) => (g === STATION_GROUP ? "stations" : g === UTILITY_GROUP ? "utilities" : GROUPS[g].name);

/** "Polder 3/3 (complete set), stations 2/4" for the groups the trade touches. */
export function holdingsAfterTrade(s: GameState, o: TradeOffer, player: number): string {
  const props = new Set(owned(s, player));
  const [lose, gain] = player === o.proposer ? [o.give_props, o.take_props] : [o.take_props, o.give_props];
  for (const q of lose) props.delete(q);
  for (const q of gain) props.add(q);
  const groups = [...new Set([...o.give_props, ...o.take_props].map((q) => BOARD[q].group))].sort((a, b) => a - b);
  const parts = groups.map((g) => {
    const members = GROUP_MEMBERS[g];
    const k = members.filter((q) => props.has(q)).length;
    const tag = k === members.length && g < STATION_GROUP ? " (complete set)" : "";
    return `${groupName(g)} ${k}/${members.length}${tag}`;
  });
  return parts.join(", ") || "no change in groups";
}

export interface AgentStats {
  decisions: number; llmCalls: number; firstTryInvalid: number; invalidReplies: number; fallbacks: number; apiErrors: number;
  promptTokens: number; completionTokens: number; cachedTokens: number; costUsd: number; costUnknownCalls: number; seconds: number;
}

/** What one decision cost and said, for the page's log (null when the model was not asked). */
export interface LLMNote {
  kind: string; // buy, jail, manage, raise_funds, respond
  reasoning: string;
  calls: number;
  costUsd: number;
  costKnown: boolean; // every call reported its cost (or the model's price is known)
  seconds: number;
  /** "invalid": two invalid replies, the safe default was played; "api": the call failed, `fallback` decided. */
  fallback: "" | "invalid" | "api";
  error: string; // why, when there was a fallback
}

/** Everything the agent carries from one decision to the next (saved with a game in the browser). */
export interface LLMAgentState {
  plan: Action[];
  planKey: string;
  manageAskedTurn: number;
  postTradeAskedTurn: number;
  ownersAtTrade: number[] | null;
  fallbackKey: string;
}

export interface LLMAgentOptions {
  name?: string;
  params?: Record<string, unknown>;
  managePolicy?: "opportunity" | "always";
  historyEvents?: number;
  cacheSystem?: boolean;
  /** Decides when a call fails (see the top of this file). Without one, the Python behaviour: a refused key or
   * missing credit ends the game (LLMFatalError is thrown), other failures play the safe default. */
  fallback?: Agent;
}

interface Decided<T> { result: T | null; apiError: string; entry: Entry }
interface Entry { round: number; turn: number; seat: number; kind: string; prompt: string; attempts: Record<string, unknown>[]; fallback: boolean; reasoning?: string }

export class LLMAgent implements Agent {
  readonly name: string;
  readonly params: Record<string, unknown>;
  readonly managePolicy: "opportunity" | "always";
  readonly historyEvents: number;
  readonly cacheSystem: boolean;
  readonly fallback: Agent | null;
  stats: AgentStats = { decisions: 0, llmCalls: 0, firstTryInvalid: 0, invalidReplies: 0, fallbacks: 0, apiErrors: 0,
    promptTokens: 0, completionTokens: 0, cachedTokens: 0, costUsd: 0, costUnknownCalls: 0, seconds: 0 };
  transcript: Entry[] = [];
  /** The latest decision's note (reset at every decision). */
  note: LLMNote | null = null;
  private system: string | null = null;
  private st: LLMAgentState = { plan: [], planKey: "", manageAskedTurn: -1, postTradeAskedTurn: -1, ownersAtTrade: null, fallbackKey: "" };

  constructor(readonly client: LLMClient, readonly model: string, o: LLMAgentOptions = {}) {
    this.name = o.name ?? model;
    this.params = { ...(o.params ?? {}) };
    this.managePolicy = o.managePolicy ?? "opportunity";
    this.historyEvents = o.historyEvents ?? 12;
    this.cacheSystem = o.cacheSystem ?? false;
    this.fallback = o.fallback ?? null;
  }

  saveState(): LLMAgentState { return JSON.parse(JSON.stringify(this.st)); }
  loadState(st: LLMAgentState): void { this.st = JSON.parse(JSON.stringify(st)); }

  /** The agent decides asynchronously; use `decide`. */
  choose(): Action { throw new Error("LLMAgent decides asynchronously: call decide()"); }

  // --- entry point ----------------------------------------------------------------------------

  async decide(s: GameState, p: number, legal: Action[]): Promise<Action> {
    this.note = null;
    this.system ??= systemPrompt(s.config.max_rounds, s.config.max_counters);
    const ph = s.phase;
    const key = `${s.turn}/${ph}/${p}`;
    const st = this.st;
    if (st.plan.length && st.planKey === key) {
      const a = st.plan.shift()!;
      if (validate(s, p, a) === null) return a;
    }
    st.plan = [];
    if (this.fallback && st.fallbackKey && st.fallbackKey === this.fallbackKey(s, p)) return this.fallback.choose(s, p, legal);

    switch (ph) {
      case Phase.BUY: return this.buy(s, p, legal);
      case Phase.JAIL: return this.jail(s, p, legal);
      case Phase.TRADE_RESPONSE: return this.respond(s, p, legal);
      case Phase.RAISE_FUNDS: return this.startPlan(key, await this.raiseFunds(s, p, legal), s, p, legal);
      case Phase.MANAGE: return this.startPlan(key, await this.manage(s, p, legal), s, p, legal);
      default: return safeDefault(s, p, legal);
    }
  }

  /** The decision a failed call hands to the fallback agent: this turn's manage phase, this debt, this answer. */
  private fallbackKey(s: GameState, p: number): string {
    return `${s.turn}/${s.phase}/${p}` + (s.phase === Phase.TRADE_RESPONSE ? `/${s.trade_id}/${s.thread.length}` : "");
  }

  /** A failed call: the fallback agent takes this decision (null without a fallback agent). */
  private failOver(s: GameState, p: number, legal: Action[], d: Decided<unknown>): Action | null {
    if (!d.apiError || !this.fallback) return null;
    this.st.fallbackKey = this.fallbackKey(s, p);
    return this.fallback.choose(s, p, legal);
  }

  private startPlan(key: string, plan: Action[] | Action, s: GameState, p: number, legal: Action[]): Action {
    if (!Array.isArray(plan)) return plan; // the fallback agent's move
    this.st.plan = plan;
    this.st.planKey = key;
    if (plan.length) return this.st.plan.shift()!;
    return safeDefault(s, p, legal);
  }

  // --- core ask / validate / retry loop -------------------------------------------------------------

  private systemMessage(): ChatMessage {
    // The system prompt is identical on every call, so with cacheSystem it carries an explicit cache
    // breakpoint (Anthropic models on OpenRouter cache only marked prefixes).
    if (!this.cacheSystem) return { role: "system", content: this.system! };
    return { role: "system", content: [{ type: "text", text: this.system!, cache_control: { type: "ephemeral" } }] };
  }

  private async ask<T>(s: GameState, p: number, kind: string, question: string, options: unknown[], replyFormat: string,
    check: (obj: Record<string, unknown>) => T): Promise<Decided<T>> {
    const prompt = decisionPrompt(s, p, kind, question, options, replyFormat, this.historyEvents);
    const messages: ChatMessage[] = [this.systemMessage(), { role: "user", content: prompt }];
    const stats = this.stats;
    stats.decisions++;
    const entry: Entry = { round: s.round, turn: s.turn, seat: p, kind, prompt, attempts: [], fallback: false };
    this.transcript.push(entry);
    const note: LLMNote = { kind, reasoning: "", calls: 0, costUsd: 0, costKnown: true, seconds: 0, fallback: "", error: "" };
    this.note = note;
    let apiError = "";
    for (let attempt = 0; attempt < 2; attempt++) {
      let comp: Completion;
      try {
        comp = await this.client.complete(this.model, messages, this.params);
      } catch (e) {
        if (!(e instanceof LLMError)) throw e;
        if (e instanceof LLMFatalError && !this.fallback) throw e; // bad key / no credit: stop rather than play on fallbacks
        stats.apiErrors++;
        entry.attempts.push({ error: `API: ${e.message}` });
        apiError = e.message;
        break;
      }
      this.add(comp, note);
      const rec: Record<string, unknown> = { reply: comp.text, prompt_tokens: comp.promptTokens, completion_tokens: comp.completionTokens, cost_usd: comp.costUsd };
      entry.attempts.push(rec);
      let obj: Record<string, unknown>, result: T;
      try {
        obj = extractJson(comp.text);
        result = check(obj);
      } catch (e) {
        if (!(e instanceof ReplyError)) throw e;
        rec.error = e.message;
        stats.invalidReplies++;
        note.error = `invalid reply: ${e.message}`;
        if (attempt === 0) {
          stats.firstTryInvalid++;
          messages.push({ role: "assistant", content: comp.text },
            { role: "user", content: `Your reply was invalid: ${e.message}. Reply again with a single valid JSON object in the requested format.` });
        }
        continue;
      }
      if (typeof obj.reasoning === "string") note.reasoning = entry.reasoning = pySlice(obj.reasoning, 1000);
      note.error = "";
      return { result, apiError: "", entry };
    }
    stats.fallbacks++;
    entry.fallback = true;
    note.fallback = apiError ? "api" : "invalid";
    if (apiError) note.error = apiError;
    return { result: null, apiError, entry };
  }

  private add(c: Completion, note: LLMNote): void {
    const st = this.stats;
    st.llmCalls++;
    st.promptTokens += c.promptTokens;
    st.completionTokens += c.completionTokens;
    st.cachedTokens += c.cachedTokens;
    st.costUsd += c.costUsd;
    st.seconds += c.seconds;
    if (!c.costKnown) st.costUnknownCalls++;
    note.calls++;
    note.costUsd += c.costUsd;
    note.seconds += c.seconds;
    note.costKnown &&= c.costKnown;
  }

  // --- decisions ------------------------------------------------------------------------------------

  private async buy(s: GameState, p: number, legal: Action[]): Promise<Action> {
    const pos = s.pending_buy;
    const sp = BOARD[pos];
    let group = "";
    if (sp.group >= 0) {
      const others = GROUP_MEMBERS[sp.group].filter((q) => q !== pos)
        .map((q) => `${plabel(q)}: ${s.owner[q] === BANK ? "unowned" : pname(s.owner[q])}`);
      group = ` Rest of its group (${groupName(sp.group)}): ` + others.join("; ") + ".";
    }
    const question = `You landed on ${plabel(pos)}, which is unowned. Price ${sp.price} fl; you have ${s.players[p].cash} fl.${group} Buy it?`;
    const options = legal.map((a) => (a.type === "Buy" ? { action: "buy" } : { action: "decline" }));
    const allowed = new Set(legal.map((a) => a.type));
    const d = await this.ask(s, p, "buy", question, options, '{"action": "buy" or "decline", "reasoning": "..."}', (obj) => {
      const a = parseBuy(obj, pos);
      if (!allowed.has(a.type)) throw new ReplyError("you cannot afford it; reply decline");
      return a;
    });
    return this.failOver(s, p, legal, d) ?? d.result ?? { type: "DeclineBuy", pos };
  }

  private async jail(s: GameState, p: number, legal: Action[]): Promise<Action> {
    const pl = s.players[p];
    const names: Partial<Record<Action["type"], string>> = { PayJailFine: "pay_fine", UseJailCard: "use_card", RollForDoubles: "roll" };
    const options = legal.map((a) => ({ action: names[a.type]! }));
    const fine = s.config.jail_fine;
    const question = `You are in jail; failed doubles rolls so far: ${pl.jail_turns} of ${s.config.max_jail_turns}. pay_fine: pay ${fine} fl, then roll `
      + "and move normally. use_card: use a get-out-of-jail card, then roll and move. roll: try for doubles; doubles move you out, and after the last failed "
      + `attempt you pay ${fine} fl and move anyway. In jail you still collect rent and avoid landing on others' properties.`;
    const d = await this.ask(s, p, "jail", question, options, '{"action": "pay_fine" or "use_card" or "roll", "reasoning": "..."}', (obj) => {
      const a = parseJail(obj);
      if (!legal.some((x) => x.type === a.type)) {
        throw new ReplyError(`that option is not available; choose from ${pyRepr(options.map((o) => o.action))}`);
      }
      return a;
    });
    return this.failOver(s, p, legal, d) ?? d.result ?? safeDefault(s, p, legal);
  }

  private async respond(s: GameState, p: number, legal: Action[]): Promise<Action> {
    const o = s.trade!;
    const other = o.proposer;
    const left = s.config.max_counters - s.counters_used;
    const canCounter = left > 0;
    const canAccept = legal.some((a) => a.type === "AcceptTrade");
    const steps = s.thread.map((step, i) => {
      const verb = i === 0 ? "proposed" : "countered";
      const w = step.proposer === p ? "you" : pname(step.proposer);
      const mark = i === s.thread.length - 1 ? "  <- the offer on the table" : "";
      return `- ${w} ${verb}: ${describeOffer(step, p)}.${offerNotes(step, p)}${mark}`;
    });
    const parts = [`Negotiation #${s.trade_id} with ${pname(other)}:`, ...steps,
      `Effects of the offer on the table: ${offerEffects(s, o, p)}`,
      `If accepted, you would hold: ${holdingsAfterTrade(s, o, p)}; ${pname(other)} would hold: ${holdingsAfterTrade(s, o, other)}.`];
    if (!canAccept) parts.push("You cannot accept it as stated (one side could not pay); " + (canCounter ? "reject it or counter." : "you must reject it."));
    if (canCounter) {
      parts.push(`You may accept, reject, or counter. A counteroffer goes back to ${pname(other)}, who may accept, reject or counter again; `
        + `${left} counteroffer${left !== 1 ? "s" : ""} left in this negotiation.`);
    } else parts.push("No counteroffers are left in this negotiation: accept or reject.");
    parts.push("Accepted trades are binding and execute immediately; messages and promises are not binding and every player sees them.");
    const options = [...(canAccept ? [{ action: "accept" }] : []), { action: "reject" }, ...(canCounter ? [{ action: "counter" }] : [])];
    const d = await this.ask(s, p, "respond", parts.join("\n"), options, RESPOND_REPLY, (obj): Action => {
      const [kind, message] = parseResponse(obj, canCounter);
      if (kind === "accept") {
        if (!canAccept) throw new ReplyError("this offer cannot be accepted (one side could not pay); reject or counter");
        return { type: "AcceptTrade", message };
      }
      if (kind === "reject") return { type: "RejectTrade", message };
      const raw = obj.counter;
      if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
        throw new ReplyError('a counteroffer needs a "counter" object with "give" and "receive"');
      }
      const r = raw as Record<string, unknown>;
      const offer = parseTrade({ ...r, to: other, message: truthyMessage(r.message) ? r.message : message }, p, s.num_players)!;
      const a: Action = { type: "CounterTrade", offer };
      const err = validate(s, p, a);
      if (err) throw new ReplyError(`counteroffer: ${err}`);
      return a;
    });
    return this.failOver(s, p, legal, d) ?? d.result ?? { type: "RejectTrade", message: "" };
  }

  private manageOptions(legal: Action[]): { type: string; property: string }[] {
    return legal.filter((a) => TYPE_NAME[a.type]).map((a) => ({ type: TYPE_NAME[a.type]!, property: BOARD[(a as { pos: number }).pos].name }));
  }

  private async manage(s: GameState, p: number, legal: Action[]): Promise<Action[] | Action> {
    const st = this.st;
    const tradeAllowed = s.trades_this_turn < s.config.max_trades_per_turn;
    let afterTrade = false;
    if (st.manageAskedTurn === s.turn) {
      // Asked already this turn: ask once more only if our negotiation ended in a deal (possibly on
      // countered terms). Only a deal changes ownership during the turn.
      const before = st.ownersAtTrade;
      st.ownersAtTrade = null;
      const accepted = before !== null && s.owner.join() !== before.join();
      if (!accepted || st.postTradeAskedTurn === s.turn || legal.length === 1) return [END_TURN];
      st.postTradeAskedTurn = s.turn;
      afterTrade = true;
    } else {
      st.manageAskedTurn = s.turn;
      st.ownersAtTrade = null;
      if (this.managePolicy === "opportunity") {
        const hasMoves = legal.some((a) => a.type === "Build" || a.type === "Unmortgage");
        if (!hasMoves && !(tradeAllowed && tradeOpportunity(s, p))) return [END_TURN];
      }
    }
    const options = this.manageOptions(legal);
    const intro = afterTrade ? "Your negotiation ended in a deal, which has been executed. " : "";
    const tradeLine = tradeAllowed ? "You may also propose ONE trade to one opponent, or set trade to null."
      : "You cannot propose another trade this turn; set trade to null.";
    const question = `${intro}It is your turn, after moving. You may manage your properties with any number of actions, executed in the order you list them. `
      + "Each option below is legal on its own right now; combined actions must still follow the rules in sequence (even building, enough cash). "
      + tradeLine;
    const d = await this.ask(s, p, "manage", question, options, MANAGE_REPLY, (obj) => {
      const acts = parseActionList(obj, Object.values(TYPE_NAME) as string[]);
      const rawTrade = obj.trade;
      const offer = tradeAllowed ? parseTrade(rawTrade, p, s.num_players) : null;
      if (!tradeAllowed && truthyMessage(rawTrade)) throw new ReplyError("you cannot propose another trade this turn; set trade to null");
      const c = s.clone();
      c.log = null;
      acts.forEach((a, k) => {
        const err = validate(c, p, a);
        if (err) throw new ReplyError(`action ${k + 1} (${describeAction(a)}): ${err}`);
        apply(c, a);
      });
      if (offer !== null) {
        const a: Action = { type: "ProposeTrade", offer };
        const err = validate(c, p, a);
        if (err) throw new ReplyError(`trade: ${err}`);
        acts.push(a);
      }
      return acts;
    });
    const fb = this.failOver(s, p, legal, d);
    if (fb) return fb;
    const plan = d.result ?? [];
    if (plan.some((a) => a.type === "ProposeTrade")) st.ownersAtTrade = [...s.owner];
    return plan; // once it runs out, the next MANAGE call ends the turn (or asks again after an accepted trade)
  }

  private async raiseFunds(s: GameState, p: number, legal: Action[]): Promise<Action[] | Action> {
    const debt = s.debts[0];
    const cash = s.players[p].cash;
    const to = debt.creditor === BANK ? "the bank" : pname(debt.creditor);
    const options = this.manageOptions(legal);
    const question = `You owe ${debt.amount} fl to ${to} (${debt.reason}) but have only ${cash} fl. Raise `
      + `at least ${debt.amount - cash} fl by selling buildings (half their cost back, evenly within a group) and/or mortgaging properties `
      + "(half the price back; sell a group's buildings first). List actions in order; they are applied until the debt is covered.";
    const startDebts = s.debts.filter((x) => x.debtor === p).length;
    const stillOwing = (c: GameState) => c.phase === Phase.RAISE_FUNDS && c.decision_player === p
      && c.debts.filter((x) => x.debtor === p).length === startDebts;
    const d = await this.ask(s, p, "raise_funds", question, options, '{"actions": [{"type": "mortgage", "property": "..."}, ...], "reasoning": "..."}', (obj) => {
      const acts = parseActionList(obj, ["sell_building", "mortgage"]);
      const c = s.clone();
      c.log = null;
      const plan: Action[] = [];
      for (let k = 0; k < acts.length; k++) {
        if (!stillOwing(c)) break;
        const a = acts[k];
        const err = validate(c, p, a);
        if (err) throw new ReplyError(`action ${k + 1} (${describeAction(a)}): ${err}`);
        apply(c, a);
        plan.push(a);
      }
      if (stillOwing(c)) {
        throw new ReplyError(`after these actions you would have ${c.players[p].cash} fl, still short of the ${debt.amount} fl you owe; add more actions`);
      }
      return plan;
    });
    const fb = this.failOver(s, p, legal, d);
    if (fb) return fb;
    return d.result ?? defaultLiquidation(s, p, stillOwing);
  }
}

/** Python truthiness of a reply's value (an empty message or trade counts as none). */
function truthyMessage(v: unknown): boolean {
  if (v === null || v === undefined || v === false || v === 0 || v === "") return false;
  if (Array.isArray(v)) return v.length > 0;
  if (typeof v === "object") return Object.keys(v).length > 0;
  return true;
}

function defaultLiquidation(s: GameState, p: number, stillOwing: (c: GameState) => boolean): Action[] {
  const c = s.clone();
  c.log = null;
  const plan: Action[] = [];
  while (stillOwing(c)) {
    const a = raiseFundsAction(c, p, legalActions(c, p));
    apply(c, a);
    plan.push(a);
  }
  return plan;
}
