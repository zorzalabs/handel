// The play page: one human seat against the RL agent and bots, entirely in the browser.
// The game model is game.ts; this file draws it and takes the human's moves. Opponents' turns play
// out at the chosen speed; win probabilities come from a Web Worker (winprob.worker.ts).
//
// LLM opponents (Claude or any OpenRouter model, with the player's own key) exist only on the page
// opened with ?llm=1: everything for them is created by this script in that mode, and the page
// otherwise looks and behaves as without them. See "LLM opponents" below.
import { tradeOffer, type Action, type TradeOffer } from "../engine/actions.js";
import { BOARD, GROUP_MEMBERS, GROUPS, PROPERTY_POSITIONS, unmortgageCost } from "../engine/board.js";
import { netWorth } from "../engine/rules.js";
import { bareClone } from "../engine/rollout.js";
import { toSnapshot } from "../engine/snapshot.js";
import { Phase, type GameEvent, type GameState } from "../engine/state.js";
import { Policy } from "../rl/policy.js";
import { makeBot } from "../bots/index.js";
import { botSeed } from "../engine/runner.js";
import { LLMAgent } from "../llm/agent.js";
import { OpenRouterClient } from "../llm/client.js";
import { LLM_MODELS, LLM_PARAMS, PRICING, cacheSystemFor, modelName, validModelId } from "../llm/models.js";
import { redact } from "../llm/redact.js";
import { MAX_RL_PLAYERS, PlayGame, SEAT_DESCRIPTIONS, type GameOptions, type LLMRecord, type Reason, type SaveData, type Seat, type SeatKind, type Step } from "./game.js";
import { dailyDate, dailyNumber, dailySeats, dailySeed } from "./daily.js";
import { parseStats, record, seatToken, shareLink, shareText, summarize, tableKey, type GameSummary, type Stats } from "./results.js";
import { KEY_EVENTS, eventText, fl, pct, setsCompleted, space } from "./text.js";

interface WinChart { setNow(round: number): void }
declare global {
  interface Window {
    HandelWinChart: { render(root: HTMLElement, o: Record<string, unknown>): WinChart };
    __play?: Record<string, unknown>;
  }
}

const SAVE_KEY = "handel-play/v1";
const SPEED_KEY = "handel-play/speed";
const THEME_KEY = "handel-play/theme";
const STATS_KEY = "handel-play/stats";
const INTRO_KEY = "handel-play/intro-seen";
const DELAYS: Record<string, number> = { slow: 1500, normal: 750, fast: 250, instant: 0 };
const ROLLOUTS = 200; // per point of the win-probability chart
const OPPONENT_KINDS: SeatKind[] = ["rl", "heuristic", "heuristic_notrade", "always_buy", "random"];
const KIND_NAMES: Record<SeatKind, string> = { human: "You", rl: "RL agent", llm: "LLM", heuristic: "Heuristic", heuristic_notrade: "No-trade bot",
  always_buy: "Buyer bot", random: "Random bot" };
const KIND_LABELS: Record<SeatKind, string> = { human: "You", rl: "RL agent", llm: "LLM", heuristic: "Heuristic bot",
  heuristic_notrade: "Heuristic bot, never trades", always_buy: "Always-buy bot (never trades)", random: "Random bot" };
const DEFAULT_KINDS: SeatKind[] = ["human", "rl", "heuristic", "heuristic"];

/** Seats from kinds (or "llm:<model id>" with ?llm=1), named "Heuristic 1", "Heuristic 2" when a kind appears more than once. */
function seatsOf(kinds: readonly string[]): Seat[] {
  const count = (k: string) => kinds.filter((x) => x === k).length;
  const seen = new Map<string, number>();
  return kinds.map((k): Seat => {
    const n = (seen.get(k) ?? 0) + 1;
    seen.set(k, n);
    if (k.startsWith("llm:")) {
      const model = k.slice(4);
      return { kind: "llm", name: count(k) > 1 ? `${modelName(model)} ${n}` : modelName(model), model };
    }
    const kind = k as SeatKind;
    return { kind, name: count(k) > 1 ? `${KIND_NAMES[kind]} ${n}` : kind === "heuristic" ? "Heuristic bot" : KIND_NAMES[kind] };
  });
}
/** "Dec 17, 2026" for daily `n` (the UTC date, in the reader's language). */
const dayText = (n: number) => new Date(dailyDate(n) + "T12:00:00Z").toLocaleDateString(undefined, { dateStyle: "medium", timeZone: "UTC" });
const randomSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;

type Verdict = "accepted" | "declined" | "countered";
interface Line { round: number; p: number; text: string; cls: string; reason?: Reason; bubble?: string; promises?: readonly string[] }
interface Outcome { offer: TradeOffer; by: number; verdict: Verdict; reason: Reason | null; counter: TradeOffer | null }

const $ = (id: string) => document.getElementById(id)!;
function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = "", text?: string): HTMLElementTagNameMap[K] {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
function button(text: string, cls: string, onClick: () => void, title = ""): HTMLButtonElement {
  const b = el("button", `btn ${cls}`.trim(), text);
  b.type = "button";
  if (title) b.title = title;
  b.addEventListener("click", onClick);
  return b;
}
function badge(p: number): HTMLElement {
  const b = el("span", "pb", "P" + p);
  b.dataset.p = String(p);
  return b;
}
const chip = (pos: number) => {
  const c = el("span", "chip");
  if (BOARD[pos].group >= 0) c.style.setProperty("--band", GROUPS[BOARD[pos].group].color);
  return c;
};

const S = {
  policy: null as unknown as Policy,
  game: null as unknown as PlayGame,
  timeline: [] as { round: number; p: number[] }[],
  lines: [] as Line[],
  view: null as GameState | null, // what the board shows while the human's roll waits for a click
  held: null as Step | null, // the step whose events wait behind "Roll the dice"
  heldEvents: [] as GameEvent[],
  skipping: false,
  timer: 0,
  speed: "normal",
  outcome: null as Outcome | null,
  worker: null as Worker | null,
  requested: new Set<number>(),
  cells: [] as { c: HTMLElement; houses: HTMLElement; tokens: HTMLElement; owner: HTMLElement | null }[],
  composer: { mode: "propose" as "propose" | "counter", partner: -1 },
  daily: null as number | null, // the daily challenge's number, when this game is one
  recorded: false, // this finished game is in the stats
  restoring: false, // replaying a saved game: no chart requests, no saves
  summary: null as GameSummary | null,
  stats: null as unknown as Stats,
  setupKinds: [...DEFAULT_KINDS] as string[],
  cellTimer: 0,
};

/** LLM opponents: only with ?llm=1 (or when the saved game has LLM seats). The key lives here, in memory. */
const L = {
  on: false,
  key: "",
  remember: false, // the key is also in localStorage (LLM_KEY_STORE)
  cap: 1, // US dollars per game
  client: null as OpenRouterClient | null, // this game's, when it has LLM seats
  thinking: null as { p: number; since: number } | null,
  timer: 0,
  stopShown: "", // the stop reason already in the log
};
const LLM_KEY_STORE = "handel-play/openrouter-key";
const LLM_CAP_STORE = "handel-play/llm-cap";
const NO_KEY = "no OpenRouter key entered";

// --- start, save, restore -----------------------------------------------------------------

async function init(): Promise<void> {
  S.stats = parseStats(localStorage.getItem(STATS_KEY));
  const saved = readSave();
  L.on = new URLSearchParams(location.search).get("llm") === "1" || !!saved?.seats?.some?.((x) => x.kind === "llm");
  bindControls();
  const res = await fetch("models/handel_rl_final.bin");
  if (!res.ok) throw new Error(`could not load the RL agent's weights (HTTP ${res.status})`);
  S.policy = Policy.fromBytes(await res.arrayBuffer());
  const linked = linkedGame();
  if (location.search) history.replaceState(null, "", location.pathname + (L.on ? "?llm=1" : ""));
  const sameGame = (d: SaveData | null, l: Wanted) => !!d && d.seed === l.seed && (d.daily ?? null) === l.daily
    && JSON.stringify(d.seats) === JSON.stringify(l.seats);
  const inProgress = !!saved && saved.moves.length > 0 && !saved.recorded;
  if (linked && !sameGame(saved, linked)
    && (!inProgress || confirm("Open the linked game? The game in progress in this browser will be lost."))) {
    startGame(linked.seed, linked.seats, linked.daily);
  } else if (!saved || !restoreGame(saved)) {
    const today = dailyNumber();
    if (S.stats.daily[today]) startGame(randomSeed(), seatsOf(DEFAULT_KINDS), null);
    else startGame(dailySeed(today), dailySeats(today), today);
  }
  render();
  if (!localStorage.getItem(INTRO_KEY)) openIntro();
  loop();
}

function openIntro(): void {
  const d = $("intro") as HTMLDialogElement;
  if (!d.open) d.showModal();
}

interface Wanted { seed: number; seats: Seat[]; daily: number | null }

/** The game the address asks for: ?daily=N, or ?seed=N with optional &seats=you,rl,heuristic,... */
function linkedGame(): Wanted | null {
  const q = new URLSearchParams(location.search);
  if (q.has("daily")) {
    const n = Number(q.get("daily"));
    if (Number.isInteger(n) && n >= 1 && n <= dailyNumber()) return { seed: dailySeed(n), seats: dailySeats(n), daily: n };
    return null;
  }
  if (!q.has("seed")) return null;
  const seed = Number(q.get("seed"));
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) return null;
  let kinds: string[] = DEFAULT_KINDS;
  if (q.has("seats")) {
    const ks = q.get("seats")!.split(",").map((k) => (k === "you" ? "human" : k));
    const known = (k: string) => (k in KIND_NAMES && k !== "llm") || (L.on && k.startsWith("llm:") && validModelId(k.slice(4)));
    if (ks.every(known) && !seatProblem(ks)) kinds = ks as SeatKind[];
  }
  return { seed, seats: seatsOf(kinds), daily: null };
}

function newWorker(): void {
  S.worker?.terminate();
  S.worker = new Worker("winprob.js", { type: "module" });
  S.worker.onmessage = (e: MessageEvent<{ round: number; p: number[] }>) => addPoint(e.data.round, e.data.p);
  S.requested.clear();
}

function resetView(): void {
  clearTimeout(S.timer);
  S.timer = 0;
  S.lines = [];
  S.outcome = null;
  S.skipping = false;
  S.view = null;
  S.held = null;
  S.heldEvents = [];
  S.summary = null;
  $("panel-log").replaceChildren();
}

/** Rebuild a saved game, its log and its opponents' reasons included. False if the save does not replay. */
function restoreGame(saved: SaveData): boolean {
  try {
    const g = PlayGame.begin(saved, S.policy, gameOptions(saved.seed, saved.seats, saved.llm ?? []));
    newWorker();
    S.game = g;
    resetView();
    S.daily = saved.daily ?? null;
    S.recorded = !!saved.recorded;
    S.timeline = saved.timeline ?? [];
    buildBoard();
    buildPlayers();
    S.restoring = true;
    for (const e of g.opening) addEventLine(e);
    g.replay(saved.moves, (step) => absorb(step, step.events));
    S.restoring = false;
    addInfo("Game restored from this browser.");
    if (g.over) finishGame(false);
    requestPoint();
    askKeyIfNeeded();
    return true;
  } catch (err) {
    S.restoring = false;
    console.warn("the saved game could not be restored; starting a new one", err);
    return false;
  }
}

function startGame(seed: number, seats: Seat[], daily: number | null): void {
  newWorker();
  S.game = new PlayGame(seed, seats, S.policy, gameOptions(seed, seats, []));
  resetView();
  S.daily = daily;
  S.recorded = false;
  S.timeline = [];
  buildBoard();
  buildPlayers();
  if (daily) addInfo(`Daily challenge #${daily} (${dayText(daily)}): the same game for everyone today. Your first try counts in your stats.`);
  // The game opens with the first player's roll already made; if that is the human, hold it.
  const log = S.game.opening;
  const k = log.findIndex((e) => e.ev === "roll" && e.p === S.game.human);
  if (k >= 0) {
    for (const e of log.slice(0, k)) addEventLine(e);
    const start = bareClone(S.game.state);
    start.players.forEach((pl) => { pl.pos = 0; pl.cash = start.config.starting_cash; });
    S.view = start;
    S.heldEvents = log.slice(k);
  } else for (const e of log) addEventLine(e);
  save();
  requestPoint();
  askKeyIfNeeded();
}

function readSave(): SaveData | null {
  try {
    const raw = localStorage.getItem(SAVE_KEY);
    return raw ? (JSON.parse(raw) as SaveData) : null;
  } catch { return null; }
}

function save(): void {
  if (S.restoring) return;
  const extra = { ...(S.daily ? { daily: S.daily } : {}), ...(S.recorded ? { recorded: true } : {}) };
  try { localStorage.setItem(SAVE_KEY, JSON.stringify(S.game.save(S.timeline, extra))); } catch { /* storage full or blocked */ }
}

// --- the game loop ------------------------------------------------------------------------

function schedule(ms: number): void {
  clearTimeout(S.timer);
  S.timer = window.setTimeout(loop, ms);
}

/** Play opponents' moves until it is the human's decision (or the game ends), pausing between visible steps. */
function loop(): void {
  S.timer = 0;
  if (($("intro") as HTMLDialogElement).open) { schedule(250); return; } // opponents wait while the intro is open
  if (L.on && (document.getElementById("llm-key-dialog") as HTMLDialogElement | null)?.open) { schedule(250); return; }
  if (S.view) { render(); return; } // waiting for "Roll the dice"
  const t0 = performance.now();
  for (;;) {
    const g = S.game;
    if (g.over || g.waiting) {
      S.skipping = false;
      if (g.over && !S.recorded) finishGame(true);
      save();
      render();
      return;
    }
    if (L.on && g.llmPending) { void thinkLLM(g); return; } // an LLM seat asks its model: wait for it
    const before = bareClone(g.state);
    const step = g.stepAuto();
    const delay = showStep(step, before);
    if (delay === null) return;
    if (delay > 0) { render(); schedule(delay); return; }
    if (performance.now() - t0 > 25) { render(); schedule(0); return; } // keep the page responsive
  }
}

/** Log an opponent's step; the pause before the next one, or null when the human's roll now waits for a click. */
function showStep(step: Step, before: GameState): number | null {
  const g = S.game;
  const k = step.player === g.human ? -1 : step.events.findIndex((e) => e.ev === "roll" && e.p === g.human);
  if (k >= 0) { // the human's turn starts: show the roll only when they click
    absorb(step, step.events.slice(0, k));
    S.view = before;
    S.held = step;
    S.heldEvents = step.events.slice(k);
    S.skipping = false;
    save();
    render();
    return null;
  }
  const shown = absorb(step, step.events);
  return S.skipping ? 0 : shown ? DELAYS[S.speed] : 0;
}

function rollDice(): void {
  const events = S.heldEvents;
  S.view = null;
  S.held = null;
  S.heldEvents = [];
  for (const e of events) addEventLine(e);
  requestPoint();
  render();
  schedule(DELAYS[S.speed]);
}

function humanMove(a: Action): void {
  const err = S.game.check(a);
  if (err) { addInfo(`Not allowed: ${err}`); render(); return; }
  if (a.type === "ProposeTrade") S.outcome = null;
  const step = S.game.play(a);
  absorb(step, step.events);
  save();
  render();
  schedule(S.skipping ? 0 : DELAYS[S.speed]);
}

/** Log a step's events and reason, note answers to the human's offers, and ask for a new chart point. */
function absorb(step: Step, events: GameEvent[]): boolean {
  let shown = false;
  for (const e of events) shown = addEventLine(e) || shown;
  const g = S.game;
  let why = step.reason && (step.action.type !== "EndTurn" || !!step.reason.llm);
  if (why && step.reason!.llm?.fallback === "api" && L.client?.stopped) { // calls stopped: say so once, not at every decision
    if (L.stopShown === step.reason!.llm.error) why = false;
    else L.stopShown = step.reason!.llm.error;
  }
  if (why) { addLine({ round: g.state.round, p: step.player, text: step.reason!.text, cls: "why", reason: step.reason! }); shown = true; }
  if (step.answered && step.answered.proposer === g.human && !step.human) {
    const t = step.action.type;
    S.outcome = { offer: step.answered, by: step.player, reason: step.reason,
      verdict: t === "AcceptTrade" ? "accepted" : t === "CounterTrade" ? "countered" : "declined",
      counter: t === "CounterTrade" ? (step.action as { offer: TradeOffer }).offer : null };
  }
  if (step.events.length === events.length && !S.restoring) requestPoint();
  return shown;
}

// --- win probabilities ---------------------------------------------------------------------

/** Ask the worker for the current round's win probabilities (once per round). */
function requestPoint(): void {
  if (S.restoring) return;
  const s = S.game.state;
  if (S.game.over || S.requested.has(s.round) || S.timeline.some((t) => t.round === s.round)) return;
  S.requested.add(s.round);
  S.worker?.postMessage({ round: s.round, snapshot: toSnapshot(s), rollouts: ROLLOUTS });
}

function addPoint(round: number, p: number[]): void {
  if (S.timeline.some((t) => t.round === round)) return;
  S.timeline.push({ round, p });
  S.timeline.sort((a, b) => a.round - b.round);
  save();
  renderChart();
}

// --- log ------------------------------------------------------------------------------------

function addEventLine(e: GameEvent): boolean {
  const text = eventText(e, S.game.names);
  if (!text) return false;
  const p = e.ev === "game_over" ? (e.winner as number) : typeof e.p === "number" ? e.p : -1;
  addLine({ round: e.round as number, p, text, cls: KEY_EVENTS.has(e.ev as string) ? "key" : "", ...(L.on ? eventTalk(e) : {}) });
  return true;
}

function addInfo(text: string): void { addLine({ round: S.game.state.round, p: -1, text, cls: "info" }); }

function addLine(line: Line): void {
  S.lines.push(line);
  const log = $("panel-log");
  const prev = S.lines[S.lines.length - 2];
  if (!prev || prev.round !== line.round) log.append(el("div", "muted small", `Round ${line.round + 1}`));
  if (line.cls === "why" && line.reason?.llm) log.append(llmNote(line.p, line.reason));
  else if (line.cls === "why") {
    const note = el("div", "note" + (S.game.seats[line.p]?.kind === "rl" ? " rl" : line.reason?.voice ? " voice" : ""));
    if (line.reason?.voice) note.append(badge(line.p), " ", voiceEl(line.reason));
    else note.append(el("p", "", line.text));
    log.append(note);
  } else {
    const row = el("div", "ev");
    if (line.p >= 0) row.append(badge(line.p));
    row.append(el("span", "", line.text));
    log.append(row);
    if (line.bubble) log.append(el("div", "bubble ev-talk", `“${line.bubble}”`));
    for (const pr of line.promises ?? []) log.append(el("div", "promise ev-talk", pr));
  }
  if (!S.restoring) log.scrollTop = log.scrollHeight;
}

// --- board and players ----------------------------------------------------------------------

function cellPlace(i: number) {
  if (i <= 10) return { row: 1, col: i + 1, side: "top" };
  if (i <= 20) return { row: i - 9, col: 11, side: "right" };
  if (i <= 30) return { row: 11, col: 31 - i, side: "bottom" };
  return { row: 41 - i, col: 1, side: "left" };
}

function buildBoard(): void {
  const board = $("board");
  board.querySelectorAll(".cell").forEach((c) => c.remove());
  S.cells = BOARD.map((sp, i) => {
    const { row, col, side } = cellPlace(i);
    const corner = i % 10 === 0;
    const c = el("div", `cell side-${side}${corner ? " corner" : ""}${sp.group < 0 && !corner ? " special" : ""}`);
    c.style.gridRow = String(row);
    c.style.gridColumn = String(col);
    if (sp.group >= 0) {
      c.style.setProperty("--band", GROUPS[sp.group].color);
      c.append(el("div", "band"));
    }
    c.append(el("div", "name", sp.name));
    if (sp.price) c.append(el("div", "price", sp.price + " fl"));
    const houses = el("div", "houses");
    const tokens = el("div", "tokens");
    c.append(houses, tokens);
    c.title = sp.name + (sp.group >= 0 ? ` (${GROUPS[sp.group].name})` : "") + (sp.price ? `, ${sp.price} fl` : "");
    c.addEventListener("click", () => showCell(i));
    board.append(c);
    return { c, houses, tokens, owner: null };
  });
}

/** A small card at the bottom of the screen: what a square is and who owns it (the board hides names on phones). */
function showCell(i: number): void {
  const s = S.view ?? S.game.state, sp = BOARD[i], box = $("cell-info");
  box.replaceChildren();
  if (sp.group >= 0) box.append(chip(i));
  const bits = [sp.name];
  if (sp.group >= 0) bits.push(GROUPS[sp.group].name);
  if (sp.price) bits.push(fl(sp.price));
  const o = s.owner[i];
  if (sp.price) bits.push(o >= 0 ? `owned by ${S.game.seats[o].name}` : "for sale");
  if (s.houses[i]) bits.push(s.houses[i] === 5 ? "a hotel" : `${s.houses[i]} ${s.houses[i] === 1 ? "house" : "houses"}`);
  if (s.mortgaged[i]) bits.push("mortgaged");
  const here = s.players.map((pl, p) => (pl.pos === i && !pl.bankrupt ? S.game.seats[p].name : "")).filter(Boolean);
  if (here.length) bits.push(`here: ${here.join(", ")}`);
  box.append(el("span", "", bits.join(" · ")));
  box.hidden = false;
  clearTimeout(S.cellTimer);
  S.cellTimer = window.setTimeout(() => { box.hidden = true; }, 4000);
}

function buildPlayers(): void {
  const root = $("players");
  root.replaceChildren();
  S.game.seats.forEach((seat, p) => {
    const card = el("div", "player");
    card.id = "player-" + p;
    const row = el("div", "row");
    row.append(badge(p), el("span", "pname", seat.name));
    const money = el("div", "money");
    money.append(el("b", "cash"), el("span", "worth muted small"));
    card.append(row, el("div", "kind", seat.kind === "llm" ? `LLM · ${seat.model}` : SEAT_DESCRIPTIONS[seat.kind]), money, el("div", "status"));
    root.append(card);
  });
  if (L.on) buildLLMBar();
}

function renderBoard(s: GameState): void {
  BOARD.forEach((_, i) => {
    const cell = S.cells[i];
    const o = s.owner[i];
    cell.c.classList.toggle("mortgaged", s.mortgaged[i]);
    if (cell.owner) { cell.owner.remove(); cell.owner = null; }
    if (o >= 0) {
      const b = el("span", "owner", "P" + o);
      b.dataset.p = String(o);
      b.title = `Owned by ${S.game.seats[o].name}` + (s.mortgaged[i] ? " (mortgaged)" : "");
      cell.c.append(b);
      cell.owner = b;
    }
    cell.houses.replaceChildren();
    const h = s.houses[i];
    if (h === 5) cell.houses.append(el("span", "hotel", "H"));
    else for (let k = 0; k < h; k++) cell.houses.append(el("span", "house"));
    cell.tokens.replaceChildren();
  });
  s.players.forEach((pl, p) => {
    if (pl.bankrupt) return;
    const t = el("span", "token" + (pl.in_jail ? " jailed" : ""), "P" + p);
    t.dataset.p = String(p);
    t.title = S.game.seats[p].name + (pl.in_jail ? " (in jail)" : "");
    S.cells[pl.pos].tokens.append(t);
  });
}

function renderPlayers(s: GameState): void {
  const g = S.game;
  s.players.forEach((pl, p) => {
    const card = $("player-" + p);
    const over = s.phase === Phase.GAME_OVER;
    const turn = S.view ? g.human : s.decision_player; // while the human's roll waits, it is already their turn
    card.classList.toggle("turn", !over && turn === p && !pl.bankrupt);
    card.classList.toggle("out", pl.bankrupt);
    card.querySelector(".cash")!.textContent = fl(pl.cash);
    card.querySelector(".worth")!.textContent = "worth " + netWorth(s, p).toLocaleString("en-US");
    const owned = s.owner.filter((o) => o === p).length;
    const st = card.querySelector(".status")!;
    st.classList.toggle("win", over && s.winner === p);
    st.textContent = over && s.winner === p ? "Winner" : pl.bankrupt ? "Bankrupt"
      : `${owned} propert${owned === 1 ? "y" : "ies"}` + (pl.in_jail ? " · in jail" : "") + (p === g.human ? " · you" : "");
  });
}

// --- the centre: whose turn, the human's choices, recent lines -------------------------------

function render(): void {
  const g = S.game;
  const s = S.view ?? g.state;
  renderBoard(s);
  renderPlayers(s);
  $("round-label").textContent = g.over ? `Game over · ${(S.summary ?? summarize(g, S.daily)).rounds} rounds` : `Round ${s.round + 1}`;
  const dice = $("dice");
  dice.replaceChildren();
  if (!S.view && s.last_roll[0]) s.last_roll.forEach((d) => dice.append(el("span", "die", String(d))));
  $("meta-line").textContent = (S.daily ? `Daily #${S.daily} · ${dayText(S.daily)}` : `Free play · game ${g.seed}`)
    + ` · you are P${g.human} · ${g.seats.length} players`;
  renderTurnLine();
  renderActions();
  renderNarration();
  renderTradeCard();
  renderProps();
  renderChart();
  if (L.on) renderLLMBar();
  ($("btn-skip") as HTMLButtonElement).disabled = g.over || g.waiting || !!S.view;
  // For tests and for anyone curious in the console.
  window.__play = { game: g, board: BOARD, timeline: S.timeline, lines: S.lines, outcome: S.outcome, waitingForRoll: !!S.view,
    daily: S.daily, summary: S.summary, stats: S.stats,
    ...(L.on ? { llm: { thinking: L.thinking, cost: g.llmCost, stopped: L.client?.stopped ?? "", hasKey: !!L.key } } : {}) };
}

function renderTurnLine(): void {
  const g = S.game;
  const line = $("turn-line");
  line.replaceChildren();
  if (g.over) {
    const w = g.state.winner;
    line.append(badge(w), el("span", "result-banner", w === g.human ? "You win!" : `${g.seats[w].name} wins`));
    return;
  }
  if (S.view || g.waiting) {
    line.append(badge(g.human), el("span", "", "Your move"));
    return;
  }
  const p = g.state.decision_player;
  if (L.thinking) {
    line.append(badge(p), el("span", "", `${g.seats[p].name} is thinking…`), el("span", "muted", `${Math.floor((performance.now() - L.thinking.since) / 1000)} s`));
    return;
  }
  line.append(badge(p), el("span", "", `${g.seats[p].name} is playing`), el("span", "muted", S.skipping ? "· skipping to your turn" : ""));
}

function renderActions(): void {
  const g = S.game;
  const box = $("actions");
  box.replaceChildren();
  if (g.over) {
    const pl = g.state.players[g.human];
    box.append(el("div", "prompt", pl.bankrupt ? "You went bankrupt." : `You finish with ${fl(netWorth(g.state, g.human))}.`),
      rowOf(button("See the results", "primary", () => openEnd()), button("New game…", "", newGameClicked)));
    return;
  }
  if (S.view) {
    box.append(rowOf(button("Roll the dice", "primary", rollDice)));
    return;
  }
  if (!g.waiting) {
    if (g.state.players[g.human].bankrupt) box.append(el("div", "prompt", "You are out of the game; the others play on."));
    return;
  }
  const s = g.state;
  const legal = g.legal();
  const me = s.players[g.human];
  const has = (t: Action["type"]) => legal.find((a) => a.type === t);
  switch (s.phase) {
    case Phase.JAIL: {
      box.append(el("div", "prompt", `You are in jail (failed rolls so far: ${me.jail_turns} of ${s.config.max_jail_turns}).`));
      const r = rowOf();
      const fine = has("PayJailFine"), card = has("UseJailCard"), roll = has("RollForDoubles");
      if (card) r.append(button("Use your jail card", "", () => humanMove(card)));
      if (fine) r.append(button(`Pay the ${s.config.jail_fine} fl fine`, "", () => humanMove(fine)));
      if (roll) r.append(button("Roll for doubles", "primary", () => humanMove(roll)));
      box.append(r);
      break;
    }
    case Phase.BUY: {
      const pos = s.pending_buy, sp = BOARD[pos];
      const buy = has("Buy"), decline = has("DeclineBuy");
      const owners = GROUP_MEMBERS[sp.group].filter((q) => q !== pos).map((q) => s.owner[q]);
      const set = owners.every((o) => o === g.human) ? " Buying it completes your set." : "";
      box.append(el("div", "prompt", `${sp.name} is for sale for ${fl(sp.price)}. You have ${fl(me.cash)}.${set}`));
      const r = rowOf();
      if (buy) r.append(button(`Buy for ${fl(sp.price)}`, "primary", () => humanMove(buy)));
      else r.append(button("Buy", "", () => undefined, "Not enough cash"));
      if (decline) r.append(button("Leave it unsold", "", () => humanMove(decline)));
      box.append(r);
      if (!buy) (r.firstChild as HTMLButtonElement).disabled = true;
      break;
    }
    case Phase.MANAGE: {
      const end = has("EndTurn")!;
      box.append(el("div", "prompt", s.roll_again ? "You rolled doubles: build, mortgage or trade, then roll again."
        : "Build, mortgage or trade (see Your properties), then end your turn."));
      const r = rowOf();
      if (canTrade()) r.append(button("Propose a trade…", "", () => openComposer("propose")));
      r.append(button(s.roll_again ? "Roll again" : "End turn", "primary", () => humanMove(end)));
      box.append(r);
      break;
    }
    case Phase.RAISE_FUNDS: {
      const owed = s.debts.filter((d) => d.debtor === g.human).reduce((t, d) => t + d.amount, 0);
      const to = s.debts[0].creditor;
      box.append(el("div", "prompt", `You owe ${fl(owed)} ${to >= 0 ? `to ${g.seats[to].name}` : "to the bank"} and have ${fl(me.cash)}. `
        + "Sell buildings or mortgage properties until you can pay."));
      const r = rowOf();
      for (const a of legal) r.append(button(actionText(a), "small", () => humanMove(a)));
      box.append(r);
      break;
    }
    case Phase.TRADE_RESPONSE: {
      const o = s.trade!;
      const countered = s.counters_used > 0;
      const outcome = S.outcome && S.outcome.verdict === "countered" && S.outcome.counter === o ? S.outcome : null;
      const offer = offerBox(o, countered ? `${g.seats[o.proposer].name} counters` : `${g.seats[o.proposer].name} offers you a trade`);
      if (outcome?.reason) offer.append(reasonEl(outcome.reason, o.proposer));
      const left = s.config.max_counters - s.counters_used;
      const r = rowOf();
      const accept = has("AcceptTrade"), reject = has("RejectTrade");
      if (accept) r.append(button("Accept", "good", () => humanMove(accept)));
      if (reject) r.append(button("Reject", "", () => humanMove(reject)));
      if (left > 0) r.append(button(`Counter… (${left} left)`, "", () => openComposer("counter")));
      offer.append(r);
      box.append(offer);
      break;
    }
  }
}

function rowOf(...items: HTMLElement[]): HTMLElement {
  const r = el("div", "row");
  r.append(...items);
  return r;
}

function actionText(a: Action): string {
  if (!("pos" in a)) return a.type;
  const sp = BOARD[a.pos];
  switch (a.type) {
    case "Build": return `Build on ${sp.name} (${sp.houseCost} fl)`;
    case "SellBuilding": return `Sell a building on ${sp.name} (+${Math.floor(sp.houseCost / 2)} fl)`;
    case "Mortgage": return `Mortgage ${sp.name} (+${sp.mortgageValue} fl)`;
    case "Unmortgage": return `Lift the mortgage on ${sp.name} (${unmortgageCost(sp)} fl)`;
    default: return `${a.type} ${sp.name}`;
  }
}

function renderNarration(): void {
  const list = $("narration");
  list.replaceChildren();
  for (const line of S.lines.slice(-9)) {
    const voice = line.reason?.voice;
    const li = el("li", line.cls + (voice ? " voice" : ""));
    if (line.p >= 0 && (line.cls !== "why" || voice)) li.append(badge(line.p));
    li.append(voice ? el("span", "voice-line", voice) : el("span", "", line.text));
    list.append(li);
  }
  list.scrollTop = list.scrollHeight;
}

// --- offers ----------------------------------------------------------------------------------

/** What the human gives and gets in an offer, and the sets each side completes with it. */
function sides(o: TradeOffer, s: GameState): HTMLElement {
  const g = S.game;
  const me = o.proposer === g.human || o.responder === g.human ? g.human : o.proposer;
  const other = me === o.proposer ? o.responder : o.proposer;
  const [give, giveCash] = me === o.proposer ? [o.give_props, o.give_cash] : [o.take_props, o.take_cash];
  const [get, getCash] = me === o.proposer ? [o.take_props, o.take_cash] : [o.give_props, o.give_cash];
  const name = (p: number) => (p === g.human ? "you" : g.seats[p].name);
  const box = (title: string, giver: number, props: readonly number[], cash: number, receiver: number) => {
    const d = el("div", "side-box");
    const h = el("h3");
    h.append(badge(giver), document.createTextNode(title));
    const ul = el("ul");
    for (const pos of props) {
      const li = el("li");
      li.append(chip(pos), el("span", "", BOARD[pos].name + (s.mortgaged[pos] ? " (mortgaged)" : "")), el("span", "muted small mono", `${BOARD[pos].price} fl`));
      ul.append(li);
    }
    if (cash) ul.append(el("li", "mono", `${fl(cash)} cash`));
    if (!props.length && !cash) ul.append(el("li", "none", "nothing"));
    d.append(h, ul);
    // what the receiver of these squares completes (it keeps its own and loses what it gives away)
    const sets = setsCompleted(s, receiver, props, receiver === me ? give : get);
    if (sets.length) d.append(el("div", "sets", `Completes ${sets.join(" and ")} for ${name(receiver)}`));
    return d;
  };
  const grid = el("div", "sides");
  const meName = me === g.human ? "You" : g.seats[me].name;
  grid.append(
    box(`${meName} give${me === g.human ? "" : "s"}`, me, give, giveCash, other),
    box(`${meName} get${me === g.human ? "" : "s"} from ${g.seats[other].name}`, other, get, getCash, me),
  );
  return grid;
}

function offerBox(o: TradeOffer, label: string, cls = ""): HTMLElement {
  const box = el("div", `offer-box ${cls}`.trim());
  box.append(el("div", "label", label), sides(o, S.game.state));
  const fromLLM = S.game.seats[o.proposer]?.kind === "llm";
  if (o.message) box.append(el("div", "bubble", `“${fromLLM ? redact(o.message) : o.message}”`));
  for (const pr of o.promises) box.append(el("div", "promise", fromLLM ? redact(pr) : pr));
  return box;
}

/** A bot's line, and the numbers behind it in a "details" toggle. */
function voiceEl(r: Reason): HTMLElement {
  const box = el("div", "voice");
  box.append(el("p", "voice-line", r.voice ?? r.text));
  if (r.details) {
    const d = el("details", "numbers");
    d.append(el("summary", "", "details"), el("p", "", r.details));
    box.append(d);
  }
  return box;
}

function reasonEl(r: Reason, p: number): HTMLElement {
  const d = el("div", "reason" + (r.options ? " rl-reason" : ""));
  if (r.llm) { d.append(...llmReasonParts(r)); return d; }
  if (r.voice) { d.append(voiceEl(r)); return d; }
  if (!r.options) { d.textContent = r.text; return d; }
  d.append(el("div", "", `${S.game.seats[p].name}'s top options:`));
  const bars = el("div", "rl-box");
  r.options.forEach((o, k) => {
    const row = el("div", "opt" + (k === 0 ? " chosen" : ""));
    const bar = el("span", "bar");
    const fill = el("i");
    fill.style.width = `${Math.round(o.p * 100)}%`;
    bar.append(fill);
    row.append(el("span", "lbl", o.label), bar, el("span", "pct", pct(o.p)));
    bars.append(row);
  });
  d.append(bars, el("div", "rl-value muted", `About ${pct(r.winChance ?? 0)} to win at a table of equals, by its own estimate.`));
  return d;
}

function renderTradeCard(): void {
  const card = $("trade-card");
  const out = S.outcome;
  card.hidden = !out;
  card.replaceChildren();
  if (!out) return;
  const g = S.game;
  const name = g.seats[out.by].name;
  const head = { accepted: `${name} accepted your offer`, declined: `${name} declined your offer`, countered: `${name} countered your offer` }[out.verdict];
  const cls = out.verdict === "accepted" ? "accepted" : out.verdict === "declined" ? "declined" : "";
  const box = el("div", `offer-box ${cls}`);
  box.append(el("div", "verdict", head), sides(out.offer, g.state));
  if (out.reason) box.append(reasonEl(out.reason, out.by));
  card.append(el("h2", "", "Your last offer"), box);
}

// --- the human's properties ------------------------------------------------------------------

function renderProps(): void {
  const g = S.game;
  const s = g.state;
  const panel = $("panel-props");
  panel.replaceChildren();
  const mine = PROPERTY_POSITIONS.filter((pos) => s.owner[pos] === g.human);
  if (!mine.length) { panel.append(el("p", "empty", "You own no properties yet.")); return; }
  const legal = S.view ? [] : g.legal();
  for (const pos of mine) {
    const sp = BOARD[pos];
    const row = el("div", "prop-row");
    const name = el("div", "prop-name");
    const h = s.houses[pos];
    const full = sp.group >= 0 && GROUP_MEMBERS[sp.group].every((q) => s.owner[q] === g.human);
    const tags = [h === 5 ? "hotel" : h ? `${h} house${h > 1 ? "s" : ""}` : "", s.mortgaged[pos] ? "mortgaged" : "", full ? "full set" : ""].filter(Boolean);
    name.append(chip(pos), el("span", "n", sp.name), el("span", "tag", tags.join(" · ")));
    const acts = el("div", "prop-acts");
    for (const a of legal) {
      if (!("pos" in a) || a.pos !== pos || a.type === "Buy" || a.type === "DeclineBuy") continue;
      const short = { Build: `Build (${sp.houseCost})`, SellBuilding: `Sell house (+${Math.floor(sp.houseCost / 2)})`,
        Mortgage: `Mortgage (+${sp.mortgageValue})`, Unmortgage: `Lift mortgage (${unmortgageCost(sp)})` }[a.type as string] ?? a.type;
      acts.append(button(short, "small", () => humanMove(a), actionText(a)));
    }
    row.append(name, acts);
    panel.append(row);
  }
}

// --- trade composer ---------------------------------------------------------------------------

function canTrade(): boolean {
  const s = S.game.state;
  return S.game.waiting && s.phase === Phase.MANAGE && s.trades_this_turn < s.config.max_trades_per_turn
    && s.manage_actions < s.config.max_manage_actions && s.players.some((pl, p) => p !== S.game.human && !pl.bankrupt);
}

function openComposer(mode: "propose" | "counter"): void {
  const g = S.game;
  const s = g.state;
  S.composer.mode = mode;
  const partner = $("composer-partner") as HTMLSelectElement;
  partner.replaceChildren();
  const others = mode === "counter" ? [s.trade!.proposer] : s.players.map((_, p) => p).filter((p) => p !== g.human && !s.players[p].bankrupt);
  for (const p of others) {
    const opt = el("option", "", `P${p} ${g.seats[p].name}`);
    opt.value = String(p);
    partner.append(opt);
  }
  partner.disabled = mode === "counter";
  $("composer-title").textContent = mode === "counter" ? "Counteroffer" : "Propose a trade";
  ($("composer-send") as HTMLButtonElement).textContent = mode === "counter" ? "Send counteroffer" : "Propose";
  let give: readonly number[] = [], take: readonly number[] = [], cash = 0, dir = "give";
  if (mode === "counter") { // start from the terms on the table, seen from the human's side
    const o = s.trade!;
    give = o.take_props; take = o.give_props;
    if (o.give_cash) { cash = o.give_cash; dir = "take"; } else if (o.take_cash) { cash = o.take_cash; dir = "give"; }
  } else if (S.composer.partner >= 0 && others.includes(S.composer.partner)) partner.value = String(S.composer.partner);
  fillComposer(Number(partner.value), give, take);
  if (L.on) ($("composer-message") as HTMLInputElement).value = "";
  ($("composer-cash") as HTMLInputElement).value = String(cash);
  ($("composer-cash-dir") as HTMLSelectElement).value = dir;
  updatePreview();
  const dlg = $("composer") as HTMLDialogElement;
  dlg.returnValue = "";
  dlg.showModal();
}

function fillComposer(partner: number, give: readonly number[] = [], take: readonly number[] = []): void {
  const g = S.game;
  const s = g.state;
  S.composer.partner = partner;
  $("composer-get-legend").textContent = `You get from ${g.seats[partner].name}`;
  const list = (root: HTMLElement, owner: number, picked: readonly number[]) => {
    root.replaceChildren();
    const props = PROPERTY_POSITIONS.filter((pos) => s.owner[pos] === owner);
    if (!props.length) root.append(el("div", "empty", "no properties"));
    for (const pos of props) {
      const sp = BOARD[pos];
      const built = sp.group < 8 && GROUP_MEMBERS[sp.group].some((q) => s.houses[q] > 0);
      const lab = el("label", built ? "off" : "");
      const box = el("input");
      box.type = "checkbox";
      box.value = String(pos);
      box.checked = picked.includes(pos);
      box.disabled = built;
      box.addEventListener("change", updatePreview);
      lab.append(box, chip(pos), el("span", "", sp.name + (s.mortgaged[pos] ? " (mortgaged)" : "")),
        el("span", "price", built ? "has buildings in its set" : `${sp.price} fl`));
      if (built) lab.title = "Sell all buildings in the color set before trading it";
      root.append(lab);
    }
  };
  list($("composer-give"), g.human, give);
  list($("composer-get"), partner, take);
  if (L.on) $("composer-message-row").hidden = g.seats[partner].kind !== "llm";
}

function composedOffer(): TradeOffer {
  const g = S.game;
  const picked = (id: string) => [...$(id).querySelectorAll<HTMLInputElement>("input:checked")].map((b) => Number(b.value));
  const raw = Number(($("composer-cash") as HTMLInputElement).value);
  const cash = Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : 0;
  const dir = ($("composer-cash-dir") as HTMLSelectElement).value;
  const message = L.on && g.seats[S.composer.partner].kind === "llm" ? ($("composer-message") as HTMLInputElement).value.trim().slice(0, 500) : "";
  return tradeOffer({ proposer: g.human, responder: S.composer.partner, give_props: picked("composer-give"),
    take_props: picked("composer-get"), give_cash: dir === "give" ? cash : 0, take_cash: dir === "take" ? cash : 0, ...(message ? { message } : {}) });
}

function composedAction(): Action {
  const o = composedOffer();
  return S.composer.mode === "counter" ? { type: "CounterTrade", offer: o } : { type: "ProposeTrade", offer: o };
}

function updatePreview(): void {
  const g = S.game;
  const o = composedOffer();
  const preview = $("composer-preview");
  preview.replaceChildren(sides(o, g.state));
  const err = g.check(composedAction());
  const send = $("composer-send") as HTMLButtonElement;
  send.disabled = !!err;
  const me = g.state.players[g.human], them = g.state.players[S.composer.partner];
  $("composer-cash-note").textContent = `you have ${fl(me.cash)} · ${g.seats[S.composer.partner].name} has ${fl(them.cash)}`;
  preview.append(err ? el("div", "problem", plainError(err)) : el("div", "ok", "Ready to send."));
}

function plainError(err: string): string {
  const e = err.replace(/^proposer/, "you").replace(/^responder/, "they");
  return e.charAt(0).toUpperCase() + e.slice(1) + ".";
}

// --- chart ------------------------------------------------------------------------------------

let chartKey = "";
function renderChart(): void {
  const tl = S.timeline;
  const s = S.game.state;
  const root = $("chart");
  if (tl.length < 2) {
    if (!root.querySelector(".empty")) root.replaceChildren(el("p", "empty", "Shown from the start of round 2."));
    chartKey = "";
    return;
  }
  const maxRound = Math.max(20, s.round, tl[tl.length - 1].round);
  const key = `${tl.length}/${maxRound}`;
  let chart = (root as unknown as { _chart?: WinChart })._chart;
  if (key !== chartKey || !chart) {
    chart = window.HandelWinChart.render(root, { timeline: tl, names: S.game.seats.map((x) => x.name), maxRound,
      tooltip: $("tooltip"), badge });
    (root as unknown as { _chart?: WinChart })._chart = chart;
    chartKey = key;
  }
  chart.setNow(s.round);
}

// --- controls -----------------------------------------------------------------------------------

function newGameClicked(): void { openSetup(); }

/** Start a game chosen in the setup dialog or on the end screen (asks first if a game is in progress). */
function begin(seed: number, seats: Seat[], daily: number | null): void {
  const g = S.game;
  if (g && !g.over && g.moves.length && !confirm("Start a new game? The current one will be lost.")) return;
  startGame(seed, seats, daily);
  render();
  loop();
}

// --- new game ------------------------------------------------------------------------------------

/** Why a table cannot be played, or "" if it can. */
function seatProblem(kinds: readonly string[]): string {
  if (kinds.filter((k) => k === "human").length !== 1) return "The table needs exactly one seat for you.";
  if (kinds.length < 2) return "Add at least one opponent.";
  if (kinds.length > 6) return "At most 5 opponents.";
  if (kinds.includes("rl") && kinds.length > MAX_RL_PLAYERS) {
    return `The RL agent was trained for tables of up to ${MAX_RL_PLAYERS} players: remove an opponent or the RL agent.`;
  }
  if (kinds.some((k) => k.startsWith("llm:") && !validModelId(k.slice(4)))) return "Enter an OpenRouter model id (vendor/model) for each LLM seat.";
  return "";
}

function openSetup(): void {
  const today = dailyNumber();
  const played = S.stats.daily[today];
  const current = S.daily === today && !S.game.over;
  $("daily-name").textContent = `Daily challenge #${today}`;
  $("daily-desc").textContent = `${dayText(today)} · the same game for everyone: you, the RL agent and two heuristic bots; `
    + `you sit in seat P${dailySeats(today).findIndex((x) => x.kind === "human")}.`;
  $("daily-status").textContent = current ? "You are playing it now; starting again replays it from the start."
    : played ? `Played: ${played.won ? "won" : "lost"} in ${played.rounds} rounds. You can play it again; only your first try counts.` : "";
  ($("setup-form").querySelector<HTMLInputElement>(`input[value="${played || current ? "free" : "daily"}"]`)!).checked = true;
  S.setupKinds = S.daily ? [...DEFAULT_KINDS] : S.game.seats.map(seatToken);
  if (L.on) $("llm-setup-slot").append($("llm-fields"));
  ($("seed-input") as HTMLInputElement).value = String(randomSeed());
  renderSetup();
  renderStats();
  ($("setup") as HTMLDialogElement).returnValue = "";
  ($("setup") as HTMLDialogElement).showModal();
}

function renderSetup(): void {
  const free = (document.querySelector<HTMLInputElement>('input[name="mode"]:checked')?.value ?? "daily") === "free";
  ($("free-options") as HTMLFieldSetElement).disabled = !free;
  $("free-options").classList.toggle("dim", !free);
  const kinds = S.setupKinds;
  const list = $("seat-list");
  list.replaceChildren();
  kinds.forEach((k, i) => {
    const li = el("li");
    const row = el("div", "row");
    row.append(badge(i));
    if (k === "human") row.append(el("span", "you", "You"));
    else {
      const sel = el("select");
      sel.setAttribute("aria-label", `Seat P${i}`);
      for (const o of OPPONENT_KINDS) sel.append(new Option(KIND_LABELS[o], o, false, o === k));
      const custom = L.on && k.startsWith("llm:") && !LLM_MODELS.some((m) => k === `llm:${m.id}`);
      if (L.on) {
        for (const m of LLM_MODELS) sel.append(new Option(`${m.name} (LLM, your key)`, `llm:${m.id}`, false, k === `llm:${m.id}`));
        sel.append(new Option("Other OpenRouter model…", "llm:other", false, custom));
      }
      sel.addEventListener("change", () => { kinds[i] = sel.value === "llm:other" ? "llm:" : sel.value; renderSetup(); });
      row.append(sel);
      if (custom) {
        const id = el("input", "model-id");
        id.placeholder = "vendor/model, e.g. openai/gpt-5.2";
        id.value = k.slice(4);
        id.setAttribute("aria-label", `Model for seat P${i}`);
        id.spellcheck = false;
        id.addEventListener("input", () => { kinds[i] = "llm:" + id.value.trim(); renderSetupProblem(); });
        row.append(id);
      }
    }
    const up = button("↑", "small ghost", () => { [kinds[i - 1], kinds[i]] = [kinds[i], kinds[i - 1]]; renderSetup(); }, "Move up");
    const down = button("↓", "small ghost", () => { [kinds[i + 1], kinds[i]] = [kinds[i], kinds[i + 1]]; renderSetup(); }, "Move down");
    up.disabled = i === 0;
    down.disabled = i === kinds.length - 1;
    row.append(up, down);
    if (k !== "human") {
      const rm = button("✕", "small ghost", () => { kinds.splice(i, 1); renderSetup(); }, "Remove");
      rm.setAttribute("aria-label", "Remove");
      rm.disabled = kinds.length <= 2;
      row.append(rm);
    }
    li.append(row);
    list.append(li);
  });
  ($("add-opponent") as HTMLButtonElement).disabled = kinds.length >= 6;
  renderSetupProblem();
}

function renderSetupProblem(): void {
  const free = (document.querySelector<HTMLInputElement>('input[name="mode"]:checked')?.value ?? "daily") === "free";
  const kinds = S.setupKinds;
  const seed = Number(($("seed-input") as HTMLInputElement).value);
  const noKey = L.on && kinds.some((k) => k.startsWith("llm:")) && !L.key ? "Enter your OpenRouter key below to seat an LLM." : "";
  const problem = free ? seatProblem(kinds) || (Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff ? "" : "The seed is a whole number from 0.") || noKey : "";
  $("setup-problem").textContent = problem;
  ($("setup-start") as HTMLButtonElement).disabled = !!problem;
}

function renderStats(): void {
  const body = $("stats-body");
  body.replaceChildren();
  const tables = Object.entries(S.stats.tables).sort((a, b) => b[1].games - a[1].games);
  const dailies = Object.values(S.stats.daily);
  if (!tables.length) { body.append(el("p", "muted small", "No finished games yet.")); return; }
  const t = el("table", "stats-table");
  const head = el("tr");
  for (const [h, c] of [["Opponents", ""], ["Games", "num"], ["Won", "num"], ["Lost", "num"], ["Fastest win", "num"]]) head.append(el("th", c, h));
  t.append(el("thead"), el("tbody"));
  t.tHead!.append(head);
  for (const [key, r] of tables) {
    const tr = el("tr");
    tr.append(el("td", "", key), el("td", "num", String(r.games)), el("td", "num", String(r.wins)), el("td", "num", String(r.losses)),
      el("td", "num", r.bestRounds ? `${r.bestRounds} rounds` : "–"));
    t.tBodies[0].append(tr);
  }
  body.append(t);
  if (dailies.length) {
    body.append(el("p", "small", `Daily challenges: ${dailies.length} played, ${dailies.filter((d) => d.won).length} won (first tries).`));
  }
}

// --- the end of a game ------------------------------------------------------------------------------

/** Note the result (once per game, in the stats) and show the end screen. */
function finishGame(show: boolean): void {
  const g = S.game;
  S.summary = summarize(g, S.daily);
  if (!S.recorded) {
    S.stats = record(S.stats, g.seats, S.summary);
    try { localStorage.setItem(STATS_KEY, JSON.stringify(S.stats)); } catch { /* storage blocked */ }
    S.recorded = true;
    save();
  }
  if (show) openEnd();
}

function openEnd(): void {
  const g = S.game;
  const sum = S.summary ?? summarize(g, S.daily);
  const dlg = $("end") as HTMLDialogElement;
  dlg.classList.toggle("won", sum.won);
  const winner = g.seats[sum.winner];
  $("end-title").textContent = sum.won ? "You win!" : `${winner.name} wins`;
  $("end-sub").textContent = `${sum.daily ? `Daily #${sum.daily} · ` : ""}${sum.rounds} rounds · `
    + (sum.reason === "turn_cap" ? "the game hit its turn limit: the highest net worth wins" : "everyone else went bankrupt");
  const tbody = ($("end-table") as HTMLTableElement).tBodies[0];
  tbody.replaceChildren();
  sum.standings.forEach((st, k) => {
    const tr = el("tr", st.seat === g.human ? "me" : "");
    const who = el("td");
    who.append(badge(st.seat), " ", st.name);
    if (st.out !== null) who.append(" ", el("span", "out", `bankrupt (${ordinal(st.out)} out)`));
    tr.append(el("td", "", String(k + 1)), who, el("td", "num", fl(st.worth)), el("td", "num", fl(st.cash)), el("td", "num", String(st.properties)));
    tbody.append(tr);
  });
  const text = shareText(sum, g.seats);
  const link = shareLink(location.origin + location.pathname, g.seed, g.seats, sum.daily);
  ($("share-text") as HTMLTextAreaElement).value = `${text}\n${link}`;
  ($("share-link") as HTMLAnchorElement).href = link;
  $("copy-note").textContent = "";
  const r = S.stats.tables[tableKey(g.seats)];
  const first = sum.daily ? S.stats.daily[sum.daily] : null;
  $("end-stats").textContent = (r ? `Against ${tableKey(g.seats)} in this browser: ${r.games} ${r.games === 1 ? "game" : "games"}, `
    + `${r.wins} won, ${r.losses} lost.` : "")
    + (first ? ` Daily #${sum.daily}, first try: ${first.won ? "won" : "lost"} in ${first.rounds} rounds.` : "")
    + (g.seats.some((x) => x.kind === "llm") ? ` The LLM seats' calls cost about ${usd(g.llmCost)}.` : "");
  dlg.returnValue = "";
  if (!dlg.open) dlg.showModal();
}

const ordinal = (n: number) => n + (n === 1 ? "st" : n === 2 ? "nd" : n === 3 ? "rd" : "th");

function bindControls(): void {
  const speed = $("speed") as HTMLSelectElement;
  S.speed = localStorage.getItem(SPEED_KEY) ?? "normal";
  if (!(S.speed in DELAYS)) S.speed = "normal";
  speed.value = S.speed;
  speed.addEventListener("change", () => {
    S.speed = speed.value;
    localStorage.setItem(SPEED_KEY, S.speed);
    if (S.timer) schedule(Math.min(DELAYS[S.speed], 50));
  });
  $("btn-skip").addEventListener("click", () => {
    S.skipping = true;
    if (!S.view) schedule(0);
    render();
  });
  $("btn-new").addEventListener("click", newGameClicked);
  $("btn-help").addEventListener("click", openIntro);
  const introSeen = () => { try { localStorage.setItem(INTRO_KEY, "1"); } catch { /* storage blocked */ } };
  $("intro-ok").addEventListener("click", introSeen); // at once, before the dialog's close event
  ($("intro") as HTMLDialogElement).addEventListener("close", () => {
    introSeen();
    if (!S.timer) loop();
  });
  for (const r of document.querySelectorAll<HTMLInputElement>('input[name="mode"]')) r.addEventListener("change", renderSetup);
  $("seed-input").addEventListener("input", renderSetup);
  $("reroll").addEventListener("click", () => { ($("seed-input") as HTMLInputElement).value = String(randomSeed()); renderSetup(); });
  $("add-opponent").addEventListener("click", () => { S.setupKinds.push("heuristic"); renderSetup(); });
  $("reset-stats").addEventListener("click", () => {
    if (!confirm("Reset your results in this browser?")) return;
    S.stats = parseStats(null);
    localStorage.removeItem(STATS_KEY);
    renderStats();
  });
  ($("setup") as HTMLDialogElement).addEventListener("close", () => {
    if (($("setup") as HTMLDialogElement).returnValue !== "start") return;
    const free = document.querySelector<HTMLInputElement>('input[name="mode"]:checked')?.value === "free";
    if (!free) { const n = dailyNumber(); begin(dailySeed(n), dailySeats(n), n); return; }
    if (seatProblem(S.setupKinds)) return;
    begin(Number(($("seed-input") as HTMLInputElement).value), seatsOf(S.setupKinds), null);
  });
  $("copy-share").addEventListener("click", async () => {
    const text = ($("share-text") as HTMLTextAreaElement).value;
    try { await navigator.clipboard.writeText(text); $("copy-note").textContent = "Copied."; }
    catch { ($("share-text") as HTMLTextAreaElement).select(); $("copy-note").textContent = "Press Ctrl+C (⌘C) to copy."; }
  });
  ($("end") as HTMLDialogElement).addEventListener("close", () => {
    const v = ($("end") as HTMLDialogElement).returnValue;
    if (v === "again") begin(randomSeed(), S.game.seats, null);
    else if (v === "new") openSetup();
  });
  const theme = localStorage.getItem(THEME_KEY);
  if (theme) document.documentElement.dataset.theme = theme;
  $("theme-toggle").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = dark ? "light" : "dark";
    localStorage.setItem(THEME_KEY, document.documentElement.dataset.theme);
  });
  for (const tab of document.querySelectorAll<HTMLButtonElement>(".tab")) {
    tab.addEventListener("click", () => {
      for (const t of document.querySelectorAll<HTMLButtonElement>(".tab")) {
        const on = t === tab;
        t.setAttribute("aria-selected", String(on));
        $("panel-" + t.dataset.tab).hidden = !on;
      }
    });
  }
  ($("composer-partner") as HTMLSelectElement).addEventListener("change", (e) => {
    fillComposer(Number((e.target as HTMLSelectElement).value));
    updatePreview();
  });
  $("composer-cash").addEventListener("input", updatePreview);
  if (L.on) bindLLMControls();
  $("composer-cash-dir").addEventListener("change", updatePreview);
  ($("composer") as HTMLDialogElement).addEventListener("close", () => {
    const dlg = $("composer") as HTMLDialogElement;
    if (dlg.returnValue !== "send") return;
    const a = composedAction();
    if (!S.game.check(a)) humanMove(a);
  });
}

// --- LLM opponents (only with ?llm=1) ----------------------------------------------------------------
//
// Claude, or any OpenRouter model, in a seat, with the player's own key: kept in memory (L.key), and in
// localStorage only when the player ticks "Remember on this device". The key is only ever sent to
// openrouter.ai, in the Authorization header (src/llm/client.ts); it is not part of the saved game.
// A call that fails or times out lets the heuristic bot make that decision, and the log says so.

const usd = (x: number) => `$${x < 0.1 ? x.toFixed(4) : x.toFixed(2)}`;
const KIND_WORDS: Record<string, string> = { buy: "buying", jail: "in jail", manage: "its turn", raise_funds: "raising cash", respond: "answering an offer" };

/** The LLM seats' agents for a new game: a client with the player's key and the game's cap, a heuristic bot as fallback. */
function gameOptions(seed: number, seats: Seat[], records: readonly LLMRecord[]): GameOptions {
  L.client?.abort();
  L.client = null;
  L.stopShown = "";
  stopThinking();
  if (!seats.some((x) => x.kind === "llm")) return {};
  const spent = records.reduce((t, m) => t + (m.r?.llm?.costUsd ?? 0), 0);
  const client = new OpenRouterClient(L.key, { capUsd: L.cap, spentUsd: spent, pricing: PRICING });
  if (!L.key) client.stopped = NO_KEY;
  L.client = client;
  return {
    llmAgent: (seat, i) => new LLMAgent(client, seat.model!, { name: seat.name, params: LLM_PARAMS, managePolicy: "opportunity",
      historyEvents: 12, cacheSystem: cacheSystemFor(seat.model!), fallback: makeBot("heuristic", botSeed(seed, i)) }),
  };
}

function stopThinking(): void {
  clearInterval(L.timer);
  L.timer = 0;
  L.thinking = null;
}

/** An LLM seat's decision: wait for its model, then go on as after any opponent's step. */
async function thinkLLM(g: PlayGame): Promise<void> {
  if (L.thinking) return;
  const before = bareClone(g.state);
  L.thinking = { p: g.state.decision_player, since: performance.now() };
  L.timer = window.setInterval(() => { if (S.game === g && L.thinking) renderTurnLine(); }, 1000);
  render();
  let step: Step;
  try {
    step = await g.stepLLM();
  } catch (err) {
    if (S.game !== g) return;
    stopThinking();
    console.error(err);
    addInfo(`An LLM seat could not move: ${(err as Error).message ?? err}`);
    render();
    return;
  }
  if (S.game !== g) return; // a new game started meanwhile
  stopThinking();
  const delay = showStep(step, before);
  save();
  if (delay === null) return;
  render();
  schedule(delay);
}

/** What a trade event's speaker said (LLM seats, and the human talking to them): shown under the event. */
function eventTalk(e: GameEvent): Pick<Line, "bubble" | "promises"> {
  const seats = S.game.seats;
  const talks = (p: number) => seats[p]?.kind === "llm" || p === S.game.human;
  const shown = (p: number, t: string) => (seats[p]?.kind === "llm" ? redact(t) : t);
  if (e.ev === "trade_proposed" || e.ev === "trade_countered") {
    const o = e.offer as TradeOffer;
    if (!talks(o.proposer)) return {};
    return { ...(o.message ? { bubble: shown(o.proposer, o.message) } : {}),
      ...(o.promises.length ? { promises: o.promises.map((x) => shown(o.proposer, x)) } : {}) };
  }
  const p = e.p as number;
  if ((e.ev === "trade_accepted" || e.ev === "trade_rejected") && e.message && talks(p)) return { bubble: shown(p, e.message as string) };
  return {};
}

/** An LLM seat's decision in the log: what it was deciding, its reasoning (or the fallback), what it cost. */
function llmNote(p: number, r: Reason): HTMLElement {
  const n = el("div", "note llm" + (r.llm!.fallback ? " fallback" : ""));
  const who = el("div", "who");
  who.append(badge(p), el("span", "", `${S.game.seats[p].name} · ${KIND_WORDS[r.llm!.kind] ?? r.llm!.kind}`));
  n.append(who, ...llmReasonParts(r));
  return n;
}

function llmReasonParts(r: Reason): HTMLElement[] {
  const x = r.llm!;
  const out: HTMLElement[] = [];
  if (x.message) out.push(el("div", "bubble", `“${x.message}”`));
  if (x.fallback) out.push(el("p", "fallback", r.text));
  else if (x.reasoning) out.push(el("p", "", x.reasoning));
  const cost = x.costKnown ? usd(x.costUsd) : "cost not reported";
  out.push(el("div", "llm-cost muted small", x.calls ? `${x.calls} call${x.calls > 1 ? "s" : ""} · ${x.seconds.toFixed(1)} s · ${cost}` : "no call made"));
  return out;
}

/** The running cost of the LLM seats, under the players (games with LLM seats only). */
function buildLLMBar(): void {
  document.getElementById("llm-bar")?.remove();
  if (!S.game.seats.some((x) => x.kind === "llm")) return;
  const bar = el("section", "card llm-bar");
  bar.id = "llm-bar";
  bar.setAttribute("aria-label", "LLM calls");
  $("players").after(bar);
}

function renderLLMBar(): void {
  const bar = document.getElementById("llm-bar");
  if (!bar) return;
  const g = S.game;
  const calls = g.llmMoves.reduce((t, m) => t + (m.r?.llm?.calls ?? 0), 0);
  const unknown = g.llmMoves.some((m) => m.r?.llm && m.r.llm.calls && !m.r.llm.costKnown);
  const row = el("div", "row spread");
  row.append(el("span", "", `LLM calls: ${calls} · about ${usd(g.llmCost)} so far${unknown ? " (some not reported)" : ""} · limit ${usd(L.cap)}`),
    button("Key and limit…", "small ghost", openKeyDialog));
  bar.replaceChildren(row);
  const stopped = L.client?.stopped;
  if (stopped) bar.append(el("div", "warn small", `LLM calls stopped: ${stopped}. The heuristic bot plays the LLM seats until you enter a key or raise the limit.`));
}

function openKeyDialog(): void {
  const dlg = $("llm-key-dialog") as HTMLDialogElement;
  $("llm-dialog-slot").append($("llm-fields"));
  ($("llm-key") as HTMLInputElement).value = L.key;
  if (!dlg.open) dlg.showModal();
}

/** A game with LLM seats and no key yet (a restored game, a link): ask for one. */
function askKeyIfNeeded(): void {
  if (L.on && L.client && !L.key) openKeyDialog();
}

function bindLLMControls(): void {
  try {
    const k = localStorage.getItem(LLM_KEY_STORE);
    if (k) { L.key = k; L.remember = true; }
    const cap = Number(localStorage.getItem(LLM_CAP_STORE));
    if (cap > 0) L.cap = cap;
  } catch { /* storage blocked */ }
  const store = (k: string, v: string | null) => { try { if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch { /* blocked */ } };

  // The key, "remember", the cap and the note: one set of fields, shown in the setup dialog or the key dialog.
  const box = el("fieldset", "llm-fields");
  box.id = "llm-fields";
  box.append(el("legend", "", "LLM opponents: your OpenRouter key"));
  const key = el("input");
  Object.assign(key, { id: "llm-key", type: "password", autocomplete: "off", spellcheck: false, placeholder: "sk-or-…", value: L.key });
  const keyRow = el("label", "llm-row");
  keyRow.append(el("span", "", "Key"), key);
  const remember = el("input");
  Object.assign(remember, { id: "llm-remember", type: "checkbox", checked: L.remember });
  const rememberRow = el("label", "llm-row small");
  rememberRow.append(remember, el("span", "", "Remember on this device (otherwise the key is forgotten when you close the page)"));
  const cap = el("input");
  Object.assign(cap, { id: "llm-cap", type: "number", min: "0.05", step: "0.05", value: String(L.cap) });
  cap.inputMode = "decimal";
  const capRow = el("label", "llm-row small");
  capRow.append(el("span", "", "Stop LLM calls at $"), cap, el("span", "muted", "per game"));
  box.append(keyRow, rememberRow, capRow, el("p", "small muted llm-note",
    "Use a key with a spending limit (set one on openrouter.ai, under Keys). The key stays in this browser and is sent only "
    + "to openrouter.ai; you pay OpenRouter for every call. In the benchmark a whole game cost about $0.04 per Claude Haiku seat, "
    + "$0.50 per Sonnet seat and $1.40 per Opus seat. Daily challenges never have LLM seats."));
  key.addEventListener("input", () => {
    L.key = key.value.trim();
    if (L.remember) store(LLM_KEY_STORE, L.key || null);
    if (L.client) { if (L.key) L.client.setKey(L.key); else L.client.stopped = NO_KEY; }
    if (($("setup") as HTMLDialogElement).open) renderSetupProblem();
  });
  remember.addEventListener("change", () => {
    L.remember = remember.checked;
    store(LLM_KEY_STORE, L.remember && L.key ? L.key : null);
  });
  cap.addEventListener("input", () => {
    const v = Number(cap.value);
    if (!(v > 0)) return;
    L.cap = v;
    store(LLM_CAP_STORE, String(v));
    L.client?.setCap(v);
  });

  const slot = el("div");
  slot.id = "llm-setup-slot";
  $("free-options").after(slot);
  slot.append(box);

  const dlg = el("dialog", "composer llm-key");
  dlg.id = "llm-key-dialog";
  dlg.setAttribute("aria-labelledby", "llm-key-title");
  const form = el("form");
  form.method = "dialog";
  const head = el("div", "composer-head");
  const title = el("h2", "", "LLM opponents");
  title.id = "llm-key-title";
  head.append(title);
  const dslot = el("div");
  dslot.id = "llm-dialog-slot";
  const foot = el("div", "composer-foot");
  const ok = el("button", "btn primary", "Continue");
  Object.assign(ok, { type: "submit", value: "ok", id: "llm-key-ok" });
  foot.append(ok);
  form.append(head, el("p", "small", "This game has LLM seats. They need your OpenRouter key; without one the heuristic bot plays for them."), dslot, foot);
  dlg.append(form);
  document.body.append(dlg);
  dlg.addEventListener("close", () => { render(); if (!S.timer && !L.thinking) loop(); });

  const msgRow = el("div", "cash-row");
  msgRow.id = "composer-message-row";
  msgRow.hidden = true;
  const msg = el("input");
  Object.assign(msg, { id: "composer-message", type: "text", maxLength: 500, placeholder: "optional: the model reads it with your offer" });
  const lab = el("label", "", "Message");
  lab.htmlFor = "composer-message";
  msgRow.append(lab, msg);
  $("composer-preview").before(msgRow);
}

init().catch((err) => {
  console.error(err);
  $("meta-line").textContent = `Could not start: ${err.message ?? err}`;
});
