// LLM opponents on the play page: Claude, or any OpenRouter model, in a seat, with the player's own key.
//
// This module is built into its own file (llm.js), loaded by the page the first time its setup dialog
// opens, or at once for a saved game or a link with LLM seats; until then the page is exactly the page
// without LLM opponents. It creates every LLM element itself and reaches the page through `PageHost`;
// it imports no page module for its state (llm.js has its own copies of what it imports).
//
// The key is kept only in memory, in this module: never in localStorage or sessionStorage (every site
// on the same github.io origin could read those), so it is gone when the page is reloaded or closed.
// It is only ever sent to openrouter.ai, in the Authorization header (src/llm/client.ts), and it is not
// part of the saved game. A call that fails or times out lets the heuristic bot make that decision, and
// the log says so.
import type { TradeOffer } from "../engine/actions.js";
import { botSeed } from "../engine/runner.js";
import type { GameEvent, GameState } from "../engine/state.js";
import { makeBot } from "../bots/index.js";
import { LLMAgent } from "../llm/agent.js";
import { MANAGEMENT_KEY, OpenRouterClient } from "../llm/client.js";
import { LLM_MODELS, LLM_PARAMS, PRICING, cacheSystemFor, modelName, validModelId } from "../llm/models.js";
import { redact } from "../llm/redact.js";
import type { GameOptions, LLMRecord, PlayGame, Reason, Seat, Step } from "./game.js";

/** What this module needs from the page (main.ts). */
export interface PageHost {
  game(): PlayGame;
  render(): void;
  renderTurnLine(): void;
  renderSetupProblem(): void;
  /** Log an opponent's step as the page does; the pause before the next one, or null. */
  showStep(step: Step, before: GameState): number | null;
  /** A copy of the board as it is now, for showStep. */
  snapshot(): GameState;
  save(): void;
  schedule(ms: number): void;
  addInfo(text: string): void;
  /** Go on playing the opponents' moves if nothing is scheduled. */
  resume(): void;
}

/** A trade event's spoken parts, shown under it in the log. */
export interface Talk { bubble?: string; promises?: readonly string[] }

const CAP_STORE = "handel-play/llm-cap";
const NO_KEY = "no OpenRouter key entered";
const KIND_WORDS: Record<string, string> = { buy: "buying", jail: "in jail", manage: "its turn", raise_funds: "raising cash", respond: "answering an offer" };
const usd = (x: number) => `$${x < 0.1 ? x.toFixed(4) : x.toFixed(2)}`;

const $ = (id: string) => document.getElementById(id)!;
function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = "", text?: string): HTMLElementTagNameMap[K] {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
function button(text: string, cls: string, onClick: () => void): HTMLButtonElement {
  const b = el("button", `btn ${cls}`.trim(), text);
  b.type = "button";
  b.addEventListener("click", onClick);
  return b;
}
function badge(p: number): HTMLElement {
  const b = el("span", "pb", "P" + p);
  b.dataset.p = String(p);
  return b;
}

/** Set up the LLM opponents on the page; what the page calls back. */
export function install(host: PageHost) {
  const L = {
    key: "", // in memory only
    cap: 1, // US dollars per game
    client: null as OpenRouterClient | null, // this game's, when it has LLM seats
    thinking: null as { p: number; since: number } | null,
    timer: 0,
    stopShown: "", // the stop reason already in the log
  };
  try {
    const cap = Number(localStorage.getItem(CAP_STORE));
    if (cap > 0) L.cap = cap;
  } catch { /* storage blocked */ }

  function stopThinking(): void {
    clearInterval(L.timer);
    L.timer = 0;
    L.thinking = null;
  }

  function openKeyDialog(): void {
    const dlg = $("llm-key-dialog") as HTMLDialogElement;
    box.hidden = false; // the setup dialog may have hidden it
    $("llm-dialog-slot").append($("llm-fields"));
    ($("llm-key") as HTMLInputElement).value = L.key;
    if (!dlg.open) dlg.showModal();
  }

  function reasonParts(r: Reason): HTMLElement[] {
    const x = r.llm!;
    const out: HTMLElement[] = [];
    if (x.message) out.push(el("div", "bubble", `“${x.message}”`));
    if (x.fallback) out.push(el("p", "fallback", r.text));
    else if (x.reasoning) out.push(el("p", "", x.reasoning));
    const cost = x.costKnown ? usd(x.costUsd) : "cost not reported";
    out.push(el("div", "llm-cost muted small", x.calls ? `${x.calls} call${x.calls > 1 ? "s" : ""} · ${x.seconds.toFixed(1)} s · ${cost}` : "no call made"));
    return out;
  }

  // The key, the cap and the note: one set of fields, shown in the setup dialog or in the key dialog.
  const box = el("fieldset", "llm-fields");
  box.id = "llm-fields";
  box.append(el("legend", "", "LLM opponents: your OpenRouter key"));
  const key = el("input");
  Object.assign(key, { id: "llm-key", type: "password", autocomplete: "off", spellcheck: false, placeholder: "sk-or-…" });
  const keyRow = el("label", "llm-row");
  keyRow.append(el("span", "", "Key"), key);
  const cap = el("input");
  Object.assign(cap, { id: "llm-cap", type: "number", min: "0.05", step: "0.05", value: String(L.cap) });
  cap.inputMode = "decimal";
  const capRow = el("label", "llm-row small");
  capRow.append(el("span", "", "Stop LLM calls at $"), cap, el("span", "muted", "per game"));
  const keyProblem = el("p", "small warn llm-key-problem");
  keyProblem.id = "llm-key-problem";
  box.append(keyRow, keyProblem, capRow, el("p", "small muted llm-note",
    "Use a key with a spending limit (set one on openrouter.ai, under Keys). The key is kept only while this page is open, "
    + "never saved: you enter it again after a reload. It is sent only to openrouter.ai; you pay OpenRouter for every call. "
    + "In the benchmark a whole game cost about $0.04 per Claude Haiku seat, $0.50 per Sonnet seat and $1.40 per Opus seat. "
    + "Daily challenges never have LLM seats."));
  key.addEventListener("input", () => {
    L.key = key.value.trim();
    keyProblem.textContent = "";
    if (L.client) { if (L.key) L.client.setKey(L.key); else L.client.stopped = NO_KEY; }
    if (($("setup") as HTMLDialogElement).open) host.renderSetupProblem();
  });
  cap.addEventListener("input", () => {
    const v = Number(cap.value);
    if (!(v > 0)) return;
    L.cap = v;
    try { localStorage.setItem(CAP_STORE, String(v)); } catch { /* blocked */ }
    L.client?.setCap(v);
  });
  // In the setup dialog (free play only): one line about the key, and the key fields once an LLM seat is picked.
  const slot = el("div");
  slot.id = "llm-setup-slot";
  const hint = el("p", "small muted llm-hint",
    "LLM opponents such as Claude need your own OpenRouter API key (with a credit limit); you pay OpenRouter for their calls.");
  hint.id = "llm-hint";
  $("free-options").after(slot);
  slot.append(hint, box);

  // The dialog that asks for the key when a game with LLM seats has none (a restored game, a link).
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
  dlg.addEventListener("close", () => { host.render(); if (!L.thinking) host.resume(); });

  // A message to an LLM seat, in the trade composer.
  const msgRow = el("div", "cash-row");
  msgRow.id = "composer-message-row";
  msgRow.hidden = true;
  const msg = el("input");
  Object.assign(msg, { id: "composer-message", type: "text", maxLength: 500, placeholder: "optional: the model reads it with your offer" });
  const lab = el("label", "", "Message");
  lab.htmlFor = "composer-message";
  msgRow.append(lab, msg);
  $("composer-preview").before(msgRow);

  return {
    modelName,
    validModelId,
    redact,

    /** The LLM seats' agents for a new game: a client with the player's key and the game's cap, a heuristic bot as fallback. */
    gameOptions(seed: number, seats: Seat[], records: readonly LLMRecord[]): GameOptions {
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
        redact,
      };
    },

    /** A game with LLM seats and no key yet: ask for one. */
    askKeyIfNeeded(): void {
      if (L.client && !L.key) openKeyDialog();
    },

    /** The opponents wait while the key dialog is open. */
    waiting: (): boolean => dlg.open,

    thinking: () => L.thinking,

    /** An LLM seat's decision: wait for its model, then go on as after any opponent's step. */
    async think(g: PlayGame): Promise<void> {
      if (L.thinking) return;
      const before = host.snapshot();
      L.thinking = { p: g.state.decision_player, since: performance.now() };
      L.timer = window.setInterval(() => { if (host.game() === g && L.thinking) host.renderTurnLine(); }, 1000);
      host.render();
      let step: Step;
      try {
        step = await g.stepLLM();
      } catch (err) {
        if (host.game() !== g) return;
        stopThinking();
        console.error(err);
        host.addInfo(`An LLM seat could not move: ${(err as Error).message ?? err}`);
        host.render();
        return;
      }
      if (host.game() !== g) return; // a new game started meanwhile
      stopThinking();
      const delay = host.showStep(step, before);
      host.save();
      if (delay === null) return;
      host.render();
      host.schedule(delay);
    },

    /** True for a fallback note that repeats why calls stopped: it is said once, not at every decision. */
    repeatsStop(r: Reason): boolean {
      if (r.llm?.fallback !== "api" || !L.client?.stopped) return false;
      if (L.stopShown === r.llm.error) return true;
      L.stopShown = r.llm.error;
      return false;
    },

    /** What a trade event's speaker said (LLM seats, and the human talking to them). */
    eventTalk(e: GameEvent): Talk {
      const g = host.game();
      const talks = (p: number) => g.seats[p]?.kind === "llm" || p === g.human;
      const shown = (p: number, t: string) => (g.seats[p]?.kind === "llm" ? redact(t) : t);
      if (e.ev === "trade_proposed" || e.ev === "trade_countered") {
        const o = e.offer as TradeOffer;
        if (!talks(o.proposer)) return {};
        return { ...(o.message ? { bubble: shown(o.proposer, o.message) } : {}),
          ...(o.promises.length ? { promises: o.promises.map((x) => shown(o.proposer, x)) } : {}) };
      }
      const p = e.p as number;
      if ((e.ev === "trade_accepted" || e.ev === "trade_rejected") && e.message && talks(p)) return { bubble: shown(p, e.message as string) };
      return {};
    },

    /** An LLM seat's decision in the log: what it was deciding, its reasoning (or the fallback), what it cost. */
    note(p: number, r: Reason): HTMLElement {
      const n = el("div", "note llm" + (r.llm!.fallback ? " fallback" : ""));
      const who = el("div", "who");
      who.append(badge(p), el("span", "", `${host.game().seats[p].name} · ${KIND_WORDS[r.llm!.kind] ?? r.llm!.kind}`));
      n.append(who, ...reasonParts(r));
      return n;
    },

    reasonParts,

    /** The running cost of the LLM seats, under the players (games with LLM seats only). */
    buildBar(): void {
      document.getElementById("llm-bar")?.remove();
      if (!host.game().seats.some((x) => x.kind === "llm")) return;
      const bar = el("section", "card llm-bar");
      bar.id = "llm-bar";
      bar.setAttribute("aria-label", "LLM calls");
      $("players").after(bar);
    },

    renderBar(): void {
      const bar = document.getElementById("llm-bar");
      if (!bar) return;
      const g = host.game();
      const calls = g.llmMoves.reduce((t, m) => t + (m.r?.llm?.calls ?? 0), 0);
      const unknown = g.llmMoves.some((m) => m.r?.llm && m.r.llm.calls && !m.r.llm.costKnown);
      const row = el("div", "row spread");
      row.append(el("span", "", `LLM calls: ${calls} · about ${usd(g.llmCost)} so far${unknown ? " (some not reported)" : ""} · limit ${usd(L.cap)}`),
        button("Key and limit…", "small ghost", openKeyDialog));
      bar.replaceChildren(row);
      const stopped = L.client?.stopped;
      if (stopped === MANAGEMENT_KEY) bar.append(el("div", "warn small", `${MANAGEMENT_KEY}. Until you enter one, the heuristic bot plays the LLM seats.`));
      else if (stopped) bar.append(el("div", "warn small", `LLM calls stopped: ${stopped}. The heuristic bot plays the LLM seats until you enter a key or raise the limit.`));
      keyProblem.textContent = stopped === MANAGEMENT_KEY ? `${MANAGEMENT_KEY}.` : "";
    },

    /** For the tests: window.__play.llm. */
    testState: (g: PlayGame) => ({ thinking: L.thinking, cost: g.llmCost, stopped: L.client?.stopped ?? "", hasKey: !!L.key }),

    /** The end screen's line about cost (games with LLM seats only). */
    costNote: (g: PlayGame): string => (g.seats.some((x) => x.kind === "llm") ? ` The LLM seats' calls cost about ${usd(g.llmCost)}.` : ""),

    // the trade composer's message (only to an LLM seat)
    clearMessage(): void { msg.value = ""; },
    showMessage(toLLM: boolean): void { msgRow.hidden = !toLLM; },
    message: (): string => msg.value.trim().slice(0, 500),

    // the setup dialog
    setupOpened(): void { slot.append(box); },
    /** Free play shows the key line, and the key fields when the table has an LLM seat; a daily challenge shows neither. */
    showSetup(free: boolean, kinds: readonly string[]): void {
      hint.hidden = !free;
      box.hidden = !free || !kinds.some((k) => k.startsWith("llm:"));
    },
    /** Add the LLM choices to a seat's list; the model id field when it is another OpenRouter model. */
    seatChoices(sel: HTMLSelectElement, k: string, i: number, onId: (kind: string) => void): HTMLInputElement | null {
      const custom = k.startsWith("llm:") && !LLM_MODELS.some((m) => k === `llm:${m.id}`);
      for (const m of LLM_MODELS) sel.append(new Option(`${m.name} (LLM, your key)`, `llm:${m.id}`, false, k === `llm:${m.id}`));
      sel.append(new Option("Other OpenRouter model…", "llm:other", false, custom));
      if (!custom) return null;
      const id = el("input", "model-id");
      id.placeholder = "vendor/model, e.g. openai/gpt-5.2";
      id.value = k.slice(4);
      id.setAttribute("aria-label", `Model for seat P${i}`);
      id.spellcheck = false;
      id.addEventListener("input", () => onId("llm:" + id.value.trim()));
      return id;
    },
    /** Why a table with LLM seats cannot start yet, or "". */
    setupProblem(kinds: readonly string[]): string {
      if (kinds.some((k) => k.startsWith("llm:") && !validModelId(k.slice(4)))) return "Enter an OpenRouter model id (vendor/model) for each LLM seat.";
      return "";
    },
    missingKey: (kinds: readonly string[]): string => (kinds.some((k) => k.startsWith("llm:")) && !L.key ? "Enter your OpenRouter key below to seat an LLM." : ""),
  };
}

export type LLMPage = ReturnType<typeof install>;
