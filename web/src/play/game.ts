// A game with one human seat: the play page's model, independent of the page (tested in Node).
//
// The engine, bots and RL agent are the parity-checked ports. The human's choices are the only input,
// so a game is fully described by its seed, its seats and the human's moves: that is what is saved,
// and loading a game replays it.
import type { Action, TradeOffer } from "../engine/actions.js";
import { apply, legalActions, newGame, validate } from "../engine/rules.js";
import { botSeed, isForced, type Agent } from "../engine/runner.js";
import { DEFAULT_CONFIG, GameState, Phase, type GameEvent } from "../engine/state.js";
import { HeuristicBot } from "../bots/heuristic.js";
import { makeBot } from "../bots/index.js";
import { RLAgent } from "../rl/agent.js";
import type { Policy } from "../rl/policy.js";
import { Names, optionLabel, pct, winChance } from "./text.js";
import { botVoice } from "./voice.js";

export type SeatKind = "human" | "rl" | "random" | "always_buy" | "heuristic" | "heuristic_notrade";
export interface Seat { kind: SeatKind; name: string }

/** Why an opponent chose what it chose, when it can say. */
export interface Reason {
  text: string; // one line: the bot's voice, or the RL agent's options in words
  voice?: string; // a bot's short, human line
  details?: string; // the exact numbers behind a bot's line
  options?: { label: string; p: number }[]; // the RL agent's most likely options
  winChance?: number; // the RL agent's value estimate as a win chance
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
};

export class PlayGame {
  readonly state: GameState;
  readonly human: number;
  readonly agents: (Agent | null)[];
  readonly names: Names;
  moves: Action[] = [];
  /** The events before the first decision (the game start and the first player's opening roll). */
  readonly opening: GameEvent[];
  private logSeen: number;

  constructor(readonly seed: number, readonly seats: Seat[], policy: Policy) {
    this.human = seats.findIndex((s) => s.kind === "human");
    if (this.human < 0 || seats.filter((s) => s.kind === "human").length !== 1) throw new Error("exactly one seat must be human");
    if (seats.length < 2 || seats.length > 6) throw new Error("a game has 2 to 6 players");
    if (seats.some((s) => s.kind === "rl") && seats.length > MAX_RL_PLAYERS) {
      throw new Error(`the RL agent plays at tables of at most ${MAX_RL_PLAYERS}`);
    }
    this.agents = seats.map((s, i) => (s.kind === "human" ? null
      : s.kind === "rl" ? new RLAgent(policy, botSeed(seed, i), s.name) : makeBot(s.kind, botSeed(seed, i))));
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

  /** The human's move. Throws if it is not allowed. */
  play(a: Action): Step {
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
    const p = s.decision_player;
    const acts = legalActions(s, p);
    const answered = s.phase === Phase.TRADE_RESPONSE ? s.trade : null;
    let a: Action, reason: Reason | null = null;
    if (isForced(s, acts)) {
      a = acts[0];
    } else {
      const agent = this.agents[p]!;
      const before = agent instanceof RLAgent ? agent.decisions : 0;
      a = agent.choose(s, p, acts);
      reason = this.reason(agent, p, a, agent instanceof RLAgent && agent.decisions > before);
    }
    apply(s, a);
    return { player: p, action: a, events: this.newEvents(), reason, human: false, answered };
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
    return { v: 1, seed: this.seed, seats: this.seats, moves: this.moves, timeline, ...extra };
  }

  /** A new game with a save's seed and seats, before any move (throws if the save is not a game). */
  static begin(data: SaveData, policy: Policy): PlayGame {
    if (data?.v !== 1 || !Number.isInteger(data.seed) || !Array.isArray(data.seats) || !Array.isArray(data.moves)) {
      throw new Error("unknown save format");
    }
    return new PlayGame(data.seed, data.seats, policy);
  }

  /** Play the human's `moves` (and everyone else's moves between them) up to the point where it waits for the
   * human again (or is over). `onStep` sees every step with the same events and reasons as when it was played.
   * Throws if a move does not fit. */
  replay(moves: readonly Action[], onStep?: (step: Step) => void): this {
    const run = (step: Step) => onStep?.(step);
    for (const m of moves) {
      while (!this.over && !this.waiting) run(this.stepAuto());
      const err = this.over ? "the game is over" : this.check(m);
      if (err) throw new Error(`saved move ${JSON.stringify(m)} does not fit: ${err}`);
      run(this.play(m));
    }
    while (!this.over && !this.waiting) run(this.stepAuto());
    return this;
  }

  /** Replay a saved game up to the point where it waits for the human (or is over). */
  static restore(data: SaveData, policy: Policy, onStep?: (step: Step) => void): PlayGame {
    return PlayGame.begin(data, policy).replay(data.moves, onStep);
  }
}
