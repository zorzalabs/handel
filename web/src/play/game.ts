// A game with one human seat: the play page's model, independent of the page (tested in Node).
//
// The engine, bots and RL agent are the parity-checked ports. The human's choices are the only input,
// so a game is fully described by its seed, its seats and the human's moves: that is what is saved,
// and loading a game replays it. LLM seats (only on the page opened with ?llm=1) are the exception:
// a model's answers cannot be replayed, so their decisions are saved too and replayed as recorded.
import type { Action, TradeOffer } from "../engine/actions.js";
import { apply, legalActions, newGame, validate } from "../engine/rules.js";
import { botSeed, isForced, type Agent } from "../engine/runner.js";
import { DEFAULT_CONFIG, GameState, Phase, type GameEvent } from "../engine/state.js";
import { HeuristicBot } from "../bots/heuristic.js";
import { makeBot } from "../bots/index.js";
import { RLAgent } from "../rl/agent.js";
import type { Policy } from "../rl/policy.js";
import type { LLMAgentState, LLMNote } from "../llm/agent.js";
import { Names, optionLabel, pct, winChance } from "./text.js";
import { botVoice } from "./voice.js";

export type SeatKind = "human" | "rl" | "random" | "always_buy" | "heuristic" | "heuristic_notrade" | "llm";
/** `model`: an LLM seat's OpenRouter model id. */
export interface Seat { kind: SeatKind; name: string; model?: string }

/** Why an opponent chose what it chose, when it can say. */
export interface Reason {
  text: string; // one line: the bot's voice, or the RL agent's options in words
  voice?: string; // a bot's short, human line
  details?: string; // the exact numbers behind a bot's line
  options?: { label: string; p: number }[]; // the RL agent's most likely options
  winChance?: number; // the RL agent's value estimate as a win chance
  llm?: LLMReason; // an LLM seat's decision
}

/** An LLM seat's decision: what it said, what it cost, and whether a fallback decided. */
export interface LLMReason {
  model: string;
  kind: string; // buy, jail, manage, raise_funds, respond
  reasoning: string; // its stated reasoning (the page's wording)
  message: string; // its reply when it accepted or rejected an offer
  fallback: "" | "invalid" | "api"; // two invalid replies (safe default) or a failed call (the heuristic bot decided)
  error: string;
  calls: number;
  costUsd: number;
  costKnown: boolean;
  seconds: number;
}

/** One decision of an LLM seat, as saved: the move, its reason, and the agent's memory afterwards. */
export interface LLMRecord { a: Action; r: Reason | null; st: LLMAgentState }

/**
 * An LLM seat's agent (`LLMAgent` in src/llm/agent.ts). Only its type is used here: the LLM code is
 * loaded by the page only when it is opened with ?llm=1, so this module must not import it.
 */
export interface LLMSeatAgent extends Agent {
  readonly model: string;
  readonly note: LLMNote | null;
  decide(s: GameState, p: number, legal: Action[]): Promise<Action>;
  saveState(): LLMAgentState;
  loadState(st: LLMAgentState): void;
}

export interface GameOptions {
  /** The agent for an LLM seat (the page builds it with the player's key and a fallback bot). */
  llmAgent?: (seat: Seat, index: number) => LLMSeatAgent;
  /** How model-written text is shown (the page's wording; unchanged when not given). */
  redact?: (text: string) => string;
}

export interface Step {
  player: number;
  action: Action;
  events: GameEvent[];
  reason: Reason | null;
  human: boolean;
  /** The offer that was on the table when this step answered it. */
  answered: TradeOffer | null;
}

export interface SaveData {
  v: 1;
  seed: number;
  seats: Seat[];
  moves: Action[];
  timeline: { round: number; p: number[] }[];
  daily?: number; // the daily challenge's number, when this is one
  recorded?: boolean; // the finished game is already in the local stats
  llm?: LLMRecord[]; // the LLM seats' decisions, in order
}

/** The RL agent's observation covers at most four players. */
export const MAX_RL_PLAYERS = 4;

export const SEAT_DESCRIPTIONS: Record<SeatKind, string> = {
  human: "you",
  rl: "RL agent",
  random: "bot · random",
  always_buy: "bot · always buys",
  heuristic: "bot · heuristic",
  heuristic_notrade: "bot · heuristic, no trades",
  llm: "LLM",
};

export class PlayGame {
  readonly state: GameState;
  readonly human: number;
  readonly agents: (Agent | null)[];
  readonly names: Names;
  moves: Action[] = [];
  /** The LLM seats' decisions so far (saved with the game). */
  llmMoves: LLMRecord[] = [];
  /** Recorded LLM decisions still to replay (a restored game). */
  private llmQueue: LLMRecord[] = [];
  private busy = false;
  private readonly redact: (text: string) => string;
  /** The events before the first decision (the game start and the first player's opening roll). */
  readonly opening: GameEvent[];
  private logSeen: number;

  constructor(readonly seed: number, readonly seats: Seat[], policy: Policy, opts: GameOptions = {}) {
    this.human = seats.findIndex((s) => s.kind === "human");
    if (this.human < 0 || seats.filter((s) => s.kind === "human").length !== 1) throw new Error("exactly one seat must be human");
    if (seats.length < 2 || seats.length > 6) throw new Error("a game has 2 to 6 players");
    if (seats.some((s) => s.kind === "rl") && seats.length > MAX_RL_PLAYERS) {
      throw new Error(`the RL agent plays at tables of at most ${MAX_RL_PLAYERS}`);
    }
    if (seats.some((s) => s.kind === "llm" && (!s.model || !opts.llmAgent))) throw new Error("an LLM seat needs a model and an agent");
    this.redact = opts.redact ?? ((t) => t);
    this.agents = seats.map((s, i) => (s.kind === "human" ? null
      : s.kind === "rl" ? new RLAgent(policy, botSeed(seed, i), s.name)
      : s.kind === "llm" ? opts.llmAgent!(s, i) : makeBot(s.kind, botSeed(seed, i))));
    this.names = new Names(seats.map((s) => s.name), this.human);
    this.state = newGame(seats.length, seed, DEFAULT_CONFIG, true);
    this.opening = [...this.state.log!];
    this.logSeen = this.opening.length;
  }

  get over(): boolean { return this.state.phase === Phase.GAME_OVER; }

  /** True when the game waits for the human (a real choice, not a forced move). */
  get waiting(): boolean {
    const s = this.state;
    return !this.over && s.decision_player === this.human && !isForced(s, legalActions(s, this.human));
  }

  /** The human's legal actions (empty unless it is their decision). */
  legal(): Action[] { return this.waiting ? legalActions(this.state, this.human) : []; }

  /** Why `a` is not allowed for the human now, or null. */
  check(a: Action): string | null {
    if (!this.waiting) return "it is not your turn to decide";
    return validate(this.state, this.human, a);
  }

  /** Events logged since the last call. */
  private newEvents(): GameEvent[] {
    const log = this.state.log!;
    const out = log.slice(this.logSeen);
    this.logSeen = log.length;
    return out;
  }

  /** True when the next move is an LLM seat's decision that needs its model (use `stepLLM`). */
  get llmPending(): boolean {
    const s = this.state;
    if (this.over || this.waiting || this.llmQueue.length) return false;
    const p = s.decision_player;
    return this.seats[p].kind === "llm" && !isForced(s, legalActions(s, p));
  }

  /** What the LLM seats have spent so far (US dollars, as reported or estimated). */
  get llmCost(): number { return this.llmMoves.reduce((t, m) => t + (m.r?.llm?.costUsd ?? 0), 0); }

  /** The human's move. Throws if it is not allowed. */
  play(a: Action): Step {
    if (this.busy) throw new Error("an LLM seat is deciding");
    const err = this.check(a);
    if (err) throw new Error(err);
    const answered = this.state.phase === Phase.TRADE_RESPONSE ? this.state.trade : null;
    this.moves.push(a);
    apply(this.state, a);
    return { player: this.human, action: a, events: this.newEvents(), reason: null, human: true, answered };
  }

  /** One move that is not the human's choice: a forced move or an opponent's decision. */
  stepAuto(): Step {
    const s = this.state;
    if (this.over) throw new Error("the game is over");
    if (this.waiting) throw new Error("waiting for the human");
    if (this.busy) throw new Error("an LLM seat is deciding");
    const p = s.decision_player;
    const acts = legalActions(s, p);
    const answered = s.phase === Phase.TRADE_RESPONSE ? s.trade : null;
    let a: Action, reason: Reason | null = null;
    if (isForced(s, acts)) {
      a = acts[0];
    } else if (this.seats[p].kind === "llm") { // a restored game: the decision as recorded
      const rec = this.llmQueue.shift();
      if (!rec) throw new Error("an LLM seat must decide: call stepLLM()");
      const err = validate(s, p, rec.a);
      if (err) throw new Error(`saved LLM move ${JSON.stringify(rec.a)} does not fit: ${err}`);
      (this.agents[p] as LLMSeatAgent).loadState(rec.st);
      a = rec.a;
      reason = rec.r;
      this.llmMoves.push(rec);
    } else {
      const agent = this.agents[p]!;
      const before = agent instanceof RLAgent ? agent.decisions : 0;
      a = agent.choose(s, p, acts);
      reason = this.reason(agent, p, a, agent instanceof RLAgent && agent.decisions > before);
    }
    apply(s, a);
    return { player: p, action: a, events: this.newEvents(), reason, human: false, answered };
  }

  /** An LLM seat's decision: asks its model (or plays its plan, or its fallback bot). Nothing else may move meanwhile. */
  async stepLLM(): Promise<Step> {
    const s = this.state;
    if (!this.llmPending) throw new Error("no LLM decision is due");
    const p = s.decision_player;
    const agent = this.agents[p] as LLMSeatAgent;
    const acts = legalActions(s, p);
    const answered = s.phase === Phase.TRADE_RESPONSE ? s.trade : null;
    this.busy = true;
    let a: Action;
    try { a = await agent.decide(s, p, acts); } finally { this.busy = false; }
    const err = validate(s, p, a);
    if (err) throw new Error(`the LLM seat's move is not allowed: ${err}`);
    const reason = this.llmReason(agent, p, a);
    this.llmMoves.push({ a, r: reason, st: agent.saveState() });
    apply(s, a);
    return { player: p, action: a, events: this.newEvents(), reason, human: false, answered };
  }

  private llmReason(agent: LLMSeatAgent, p: number, a: Action): Reason | null {
    const n = agent.note;
    if (!n) return null;
    const redact = this.redact;
    const reasoning = redact(n.reasoning);
    const message = a.type === "AcceptTrade" || a.type === "RejectTrade" ? redact(a.message) : "";
    const name = this.seats[p].name;
    const text = n.fallback === "api" ? `${name}'s call failed (${n.error}): the heuristic bot made this decision.`
      : n.fallback === "invalid" ? `${name}'s replies were invalid twice, so it played safe.`
      : reasoning || message;
    return { text, llm: { model: agent.model, kind: n.kind, reasoning, message, fallback: n.fallback, error: n.error,
      calls: n.calls, costUsd: n.costUsd, costKnown: n.costKnown, seconds: n.seconds } };
  }

  /** Why the agent in seat `p` chose `a` (called before `a` is applied). */
  private reason(agent: Agent, p: number, a: Action, asked: boolean): Reason | null {
    const s = this.state;
    if (agent instanceof RLAgent) {
      if (!asked || !agent.last) return null;
      const { dist, candidates } = agent.last;
      const order = [...dist.legal.keys()].sort((x, y) => dist.logp[y] - dist.logp[x]).slice(0, 3);
      const options = order.map((k) => ({ label: optionLabel(dist.legal[k], s, candidates, this.names), p: Math.exp(dist.logp[k]) }));
      const chance = winChance(dist.value, s.num_players);
      return { text: `Top options: ${options.map((o) => `${o.label} ${pct(o.p)}`).join(", ")}. `
        + `About ${pct(chance)} to win at a table of equals.`, options, winChance: chance };
    }
    if (s.phase !== Phase.TRADE_RESPONSE || s.trade === null) return null;
    const kind = this.seats[p].kind;
    const buffer = agent instanceof HeuristicBot ? agent.buffer(s, p) : 0; // cached for this turn: no side effects
    const countersLeft = s.counters_used < s.config.max_counters;
    const v = botVoice(kind, s, p, s.trade, a, buffer, this.names, countersLeft);
    return { text: v.line, voice: v.line, details: v.details };
  }

  save(timeline: SaveData["timeline"] = [], extra: Pick<SaveData, "daily" | "recorded"> = {}): SaveData {
    return { v: 1, seed: this.seed, seats: this.seats, moves: this.moves, timeline, ...extra,
      ...(this.llmMoves.length ? { llm: this.llmMoves } : {}) };
  }

  /** A new game with a save's seed and seats, before any move (throws if the save is not a game). */
  static begin(data: SaveData, policy: Policy, opts: GameOptions = {}): PlayGame {
    if (data?.v !== 1 || !Number.isInteger(data.seed) || !Array.isArray(data.seats) || !Array.isArray(data.moves)) {
      throw new Error("unknown save format");
    }
    const g = new PlayGame(data.seed, data.seats, policy, opts);
    g.llmQueue = Array.isArray(data.llm) ? [...data.llm] : [];
    return g;
  }

  /** Play the human's `moves` (and everyone else's moves between them) up to the point where it waits for the
   * human again (or is over, or an LLM seat must ask its model). `onStep` sees every step with the same events and
   * reasons as when it was played. Throws if a move does not fit. */
  replay(moves: readonly Action[], onStep?: (step: Step) => void): this {
    const run = (step: Step) => onStep?.(step);
    const auto = () => !this.over && !this.waiting && !this.llmPending;
    for (const m of moves) {
      while (auto()) run(this.stepAuto());
      const err = this.over ? "the game is over" : this.check(m);
      if (err) throw new Error(`saved move ${JSON.stringify(m)} does not fit: ${err}`);
      run(this.play(m));
    }
    while (auto()) run(this.stepAuto());
    return this;
  }

  /** Replay a saved game up to the point where it waits for the human (or is over). */
  static restore(data: SaveData, policy: Policy, onStep?: (step: Step) => void, opts: GameOptions = {}): PlayGame {
    return PlayGame.begin(data, policy, opts).replay(data.moves, onStep);
  }
}
