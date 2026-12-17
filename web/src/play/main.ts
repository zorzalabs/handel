// The play page: one human seat against the RL agent and bots, entirely in the browser.
// The game model is game.ts; this file draws it and takes the human's moves. Opponents' turns play
// out at the chosen speed; win probabilities come from a Web Worker (winprob.worker.ts).
import { tradeOffer, type Action, type TradeOffer } from "../engine/actions.js";
import { BOARD, GROUP_MEMBERS, GROUPS, PROPERTY_POSITIONS, unmortgageCost } from "../engine/board.js";
import { netWorth } from "../engine/rules.js";
import { bareClone } from "../engine/rollout.js";
import { toSnapshot } from "../engine/snapshot.js";
import { Phase, type GameEvent, type GameState } from "../engine/state.js";
import { Policy } from "../rl/policy.js";
import { PlayGame, SEAT_DESCRIPTIONS, type Reason, type SaveData, type Seat, type Step } from "./game.js";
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
const DELAYS: Record<string, number> = { slow: 1500, normal: 750, fast: 250, instant: 0 };
const ROLLOUTS = 200; // per point of the win-probability chart
const SEATS: Seat[] = [
  { kind: "human", name: "You" }, { kind: "rl", name: "RL agent" },
  { kind: "heuristic", name: "Heuristic 1" }, { kind: "heuristic", name: "Heuristic 2" },
];

type Verdict = "accepted" | "declined" | "countered";
interface Line { round: number; p: number; text: string; cls: string }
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
};

// --- start, save, restore -----------------------------------------------------------------

async function init(): Promise<void> {
  bindControls();
  const res = await fetch("models/handel_rl_final.bin");
  if (!res.ok) throw new Error(`could not load the RL agent's weights (HTTP ${res.status})`);
  S.policy = Policy.fromBytes(await res.arrayBuffer());
  S.worker = new Worker("winprob.js", { type: "module" });
  S.worker.onmessage = (e: MessageEvent<{ round: number; p: number[] }>) => addPoint(e.data.round, e.data.p);
  // ?seed=N starts a new game with that seed (for tests and for sharing a starting position).
  const params = new URLSearchParams(location.search);
  const wanted = params.has("seed") ? Number(params.get("seed")) : NaN;
  if (params.has("seed")) history.replaceState(null, "", location.pathname);
  const saved = Number.isInteger(wanted) && wanted >= 0 ? null : readSave();
  let restored = false;
  if (saved) {
    try {
      S.game = PlayGame.restore(saved, S.policy);
      S.timeline = saved.timeline ?? [];
      restored = true;
    } catch (err) {
      console.warn("the saved game could not be restored; starting a new one", err);
    }
  }
  if (!restored) startGame(Number.isInteger(wanted) && wanted >= 0 ? wanted : undefined);
  else {
    buildBoard();
    buildPlayers();
    S.lines = [];
    $("panel-log").replaceChildren();
    for (const e of S.game.state.log!) addEventLine(e);
    addInfo("Game restored from this browser.");
  }
  requestPoint();
  render();
  loop();
}

function startGame(seed = crypto.getRandomValues(new Uint32Array(1))[0] >>> 1): void {
  clearTimeout(S.timer);
  S.game = new PlayGame(seed, SEATS, S.policy);
  S.timeline = [];
  S.requested.clear();
  S.lines = [];
  S.outcome = null;
  S.skipping = false;
  $("panel-log").replaceChildren();
  buildBoard();
  buildPlayers();
  // The game opens with the first player's roll already made; if that is the human, hold it.
  const log = S.game.state.log!;
  const k = log.findIndex((e) => e.ev === "roll" && e.p === S.game.human);
  if (k >= 0) {
    for (const e of log.slice(0, k)) addEventLine(e);
    const start = bareClone(S.game.state);
    start.players.forEach((pl) => { pl.pos = 0; pl.cash = start.config.starting_cash; });
    S.view = start;
    S.heldEvents = log.slice(k);
    S.held = null;
  } else for (const e of log) addEventLine(e);
  save();
  requestPoint();
}

function readSave(): SaveData | null {
  try {
    const raw = localStorage.getItem(SAVE_KEY);
    return raw ? (JSON.parse(raw) as SaveData) : null;
  } catch { return null; }
}

function save(): void {
  try { localStorage.setItem(SAVE_KEY, JSON.stringify(S.game.save(S.timeline))); } catch { /* storage full or blocked */ }
}

// --- the game loop ------------------------------------------------------------------------

function schedule(ms: number): void {
  clearTimeout(S.timer);
  S.timer = window.setTimeout(loop, ms);
}

/** Play opponents' moves until it is the human's decision (or the game ends), pausing between visible steps. */
function loop(): void {
  S.timer = 0;
  if (S.view) { render(); return; } // waiting for "Roll the dice"
  const t0 = performance.now();
  for (;;) {
    const g = S.game;
    if (g.over || g.waiting) {
      S.skipping = false;
      save();
      render();
      return;
    }
    const before = bareClone(g.state);
    const step = g.stepAuto();
    const k = step.player === g.human ? -1 : step.events.findIndex((e) => e.ev === "roll" && e.p === g.human);
    if (k >= 0) { // the human's turn starts: show the roll only when they click
      absorb(step, step.events.slice(0, k));
      S.view = before;
      S.held = step;
      S.heldEvents = step.events.slice(k);
      S.skipping = false;
      save();
      render();
      return;
    }
    const shown = absorb(step, step.events);
    const delay = S.skipping ? 0 : shown ? DELAYS[S.speed] : 0;
    if (delay > 0) { render(); schedule(delay); return; }
    if (performance.now() - t0 > 25) { render(); schedule(0); return; } // keep the page responsive
  }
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
  const why = step.reason && step.action.type !== "EndTurn";
  if (why) { addLine({ round: g.state.round, p: step.player, text: step.reason!.text, cls: "why" }); shown = true; }
  if (step.answered && step.answered.proposer === g.human && !step.human) {
    const t = step.action.type;
    S.outcome = { offer: step.answered, by: step.player, reason: step.reason,
      verdict: t === "AcceptTrade" ? "accepted" : t === "CounterTrade" ? "countered" : "declined",
      counter: t === "CounterTrade" ? (step.action as { offer: TradeOffer }).offer : null };
  }
  if (step.events.length === events.length) requestPoint();
  return shown;
}

// --- win probabilities ---------------------------------------------------------------------

/** Ask the worker for the current round's win probabilities (once per round). */
function requestPoint(): void {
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
  addLine({ round: e.round as number, p, text, cls: KEY_EVENTS.has(e.ev as string) ? "key" : "" });
  return true;
}

function addInfo(text: string): void { addLine({ round: S.game.state.round, p: -1, text, cls: "info" }); }

function addLine(line: Line): void {
  S.lines.push(line);
  const log = $("panel-log");
  const prev = S.lines[S.lines.length - 2];
  if (!prev || prev.round !== line.round) log.append(el("div", "muted small", `Round ${line.round + 1}`));
  if (line.cls === "why") {
    const note = el("div", "note" + (S.game.seats[line.p]?.kind === "rl" ? " rl" : ""));
    note.append(el("p", "", line.text));
    log.append(note);
  } else {
    const row = el("div", "ev");
    if (line.p >= 0) row.append(badge(line.p));
    row.append(el("span", "", line.text));
    log.append(row);
  }
  log.scrollTop = log.scrollHeight;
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
    board.append(c);
    return { c, houses, tokens, owner: null };
  });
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
    card.append(row, el("div", "kind", SEAT_DESCRIPTIONS[seat.kind]), money, el("div", "status"));
    root.append(card);
  });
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
  $("round-label").textContent = g.over ? `Game over · round ${s.round + 1}` : `Round ${s.round + 1}`;
  const dice = $("dice");
  dice.replaceChildren();
  if (!S.view && s.last_roll[0]) s.last_roll.forEach((d) => dice.append(el("span", "die", String(d))));
  $("meta-line").textContent = `Game ${g.seed} · you are P${g.human} · ${g.seats.length} players`;
  renderTurnLine();
  renderActions();
  renderNarration();
  renderTradeCard();
  renderProps();
  renderChart();
  ($("btn-skip") as HTMLButtonElement).disabled = g.over || g.waiting || !!S.view;
  // For tests and for anyone curious in the console.
  window.__play = { game: g, board: BOARD, timeline: S.timeline, lines: S.lines, outcome: S.outcome, waitingForRoll: !!S.view };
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
  line.append(badge(p), el("span", "", `${g.seats[p].name} is playing`), el("span", "muted", S.skipping ? "· skipping to your turn" : ""));
}

function renderActions(): void {
  const g = S.game;
  const box = $("actions");
  box.replaceChildren();
  if (g.over) {
    const pl = g.state.players[g.human];
    box.append(el("div", "prompt", pl.bankrupt ? "You went bankrupt." : `You finish with ${fl(netWorth(g.state, g.human))}.`),
      rowOf(button("New game", "primary", newGameClicked)));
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
        : "Build, mortgage or trade (your properties are listed on the right), then end your turn."));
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
    const li = el("li", line.cls);
    if (line.p >= 0 && line.cls !== "why") li.append(badge(line.p));
    li.append(el("span", "", line.text));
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
  if (o.message) box.append(el("div", "bubble", `“${o.message}”`));
  return box;
}

function reasonEl(r: Reason, p: number): HTMLElement {
  const d = el("div", "reason" + (r.options ? " rl-reason" : ""));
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
}

function composedOffer(): TradeOffer {
  const g = S.game;
  const picked = (id: string) => [...$(id).querySelectorAll<HTMLInputElement>("input:checked")].map((b) => Number(b.value));
  const raw = Number(($("composer-cash") as HTMLInputElement).value);
  const cash = Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : 0;
  const dir = ($("composer-cash-dir") as HTMLSelectElement).value;
  return tradeOffer({ proposer: g.human, responder: S.composer.partner, give_props: picked("composer-give"),
    take_props: picked("composer-get"), give_cash: dir === "give" ? cash : 0, take_cash: dir === "take" ? cash : 0 });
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

function newGameClicked(): void {
  const g = S.game;
  if (g && !g.over && g.moves.length && !confirm("Start a new game? The current one will be lost.")) return;
  S.worker?.terminate();
  S.worker = new Worker("winprob.js", { type: "module" });
  S.worker.onmessage = (e: MessageEvent<{ round: number; p: number[] }>) => addPoint(e.data.round, e.data.p);
  S.view = null;
  S.held = null;
  startGame();
  render();
  loop();
}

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
  $("composer-cash-dir").addEventListener("change", updatePreview);
  ($("composer") as HTMLDialogElement).addEventListener("close", () => {
    const dlg = $("composer") as HTMLDialogElement;
    if (dlg.returnValue !== "send") return;
    const a = composedAction();
    if (!S.game.check(a)) humanMove(a);
  });
}

init().catch((err) => {
  console.error(err);
  $("meta-line").textContent = `Could not start: ${err.message ?? err}`;
});
