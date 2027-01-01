// Listen mode for the replay viewer: two buttons above the board, and a panel at the bottom that
// plays the voices, moves the board along and shows who is talking, with captions.
// Bundled into viewer/listen.js by scripts/build-listen.mjs. The viewer (viewer/app.js) works without
// it: if this file, the audio list or a voice file cannot be loaded, the replay stays as it was.
import { aboutMinutes, isAudioList, linesFor, type AudioList, type Version, type VoiceLine } from "./playlist";
import { ListenPlayer, type Sound, type State, type View } from "./player";

/** What viewer/app.js offers. It also sends "handel:replay" and "handel:frame" events. */
interface Viewer {
  readonly url: string | null;
  show(frame: number): void;
}
declare global {
  interface Window { HandelViewer?: Viewer }
}

/** Replays with voices, and their audio lists. */
const VOICES: Record<string, string> = { "replays/claude_phase3_seed1.json": "voices/kielce.json" };
const STALL_MS = 15000;

const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls = "", text?: string): HTMLElementTagNameMap[K] => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};
const button = (cls: string, text: string, onClick: () => void): HTMLButtonElement => {
  const b = el("button", cls, text);
  b.type = "button";
  b.addEventListener("click", onClick);
  return b;
};
const credit = (): HTMLAnchorElement => {
  const a = el("a", "", "elevenlabs.io");
  a.href = "https://elevenlabs.io";
  return a;
};
const nameOf = (speaker: string): string => "Claude " + speaker[0].toUpperCase() + speaker.slice(1);

/** One audio element for every line: phones allow the later lines because the first one was tapped. */
class AudioSound implements Sound {
  private audio = new Audio();
  private stall: ReturnType<typeof setTimeout> | undefined;

  constructor(private onEnded: () => void, private onFailed: () => void) {
    this.audio.addEventListener("ended", () => { this.disarm(); this.onEnded(); });
    this.audio.addEventListener("playing", () => this.disarm());
    this.audio.addEventListener("waiting", () => this.arm());
    this.audio.addEventListener("error", () => { if (this.audio.hasAttribute("src")) this.onFailed(); });
  }

  play(url: string): Promise<void> {
    this.audio.src = url;
    this.arm();
    return this.audio.play();
  }
  pause(): void { this.disarm(); this.audio.pause(); }
  resume(): Promise<void> { this.arm(); return this.audio.play(); }
  stop(): void {
    this.disarm();
    this.audio.pause();
    this.audio.removeAttribute("src");
    this.audio.load();
  }

  private arm(): void {
    clearTimeout(this.stall);
    this.stall = setTimeout(() => this.onFailed(), STALL_MS);
  }
  private disarm(): void { clearTimeout(this.stall); }
}

function setUp(viewer: Viewer): void {
  const layout = document.getElementById("layout")!;
  const controls = document.querySelector<HTMLElement>(".controls")!;
  let list: AudioList | null = null;
  let base = "";
  let wantedFrame = -1;

  // --- the buttons above the board
  const strip = el("section", "listen-start");
  strip.hidden = true;
  strip.setAttribute("aria-label", "Listen to this game");
  const stripTitle = el("h2", "", "Hear Opus and Sonnet argue over Kielce. AI voices: ");
  stripTitle.append(credit());
  const listenBtn = button("btn primary", "Listen", () => start("short"));
  const allBtn = button("btn", "Hear all offers", () => start("full"));
  const note = el("p", "listen-note");
  note.setAttribute("role", "status");
  note.hidden = true;
  const stripButtons = el("div", "listen-start-buttons");
  stripButtons.append(listenBtn, allBtn);
  strip.append(stripTitle, stripButtons, note);
  document.getElementById("board")!.before(strip); // inside the layout, so picking a game scrolls to it

  // --- the panel, in place of the playback controls while listening
  const dock = el("section", "listen-dock");
  dock.hidden = true;
  dock.setAttribute("aria-label", "Listen");
  const bar = el("i");
  const progress = el("div", "listen-progress");
  progress.append(bar);
  const head = el("div", "listen-head");
  const title = el("h2", "", "Listen · AI voices: ");
  title.append(credit());
  const where = el("span", "listen-where");
  const closeBtn = button("btn icon listen-close", "✕", () => player.stop());
  closeBtn.setAttribute("aria-label", "Close Listen");
  head.append(title, where, closeBtn);
  const who = el("div", "listen-who");
  const caption = el("p", "listen-caption");
  const promise = el("p", "listen-promise");
  const text = el("div", "listen-text");
  text.append(caption, promise);
  const pauseBtn = button("btn primary", "Pause", () => player.toggle());
  const skipBtn = button("btn", "Skip", () => player.skip());
  const againBtn = button("btn primary", "Listen again", () => start("short"));
  const allAgainBtn = button("btn", "Hear all offers", () => start("full"));
  const buttons = el("div", "listen-buttons");
  buttons.append(pauseBtn, skipBtn, againBtn, allAgainBtn);
  dock.append(progress, head, who, text, buttons);
  controls.before(dock);

  const show = (frame: number): void => { wantedFrame = frame; viewer.show(frame); };

  /** Mark who is talking, in the panel and on the player cards. Null: nobody. */
  const highlight = (speaker: string | null): void => {
    for (const s of who.querySelectorAll<HTMLElement>(".listen-speaker")) {
      const on = s.dataset.speaker === speaker;
      s.classList.toggle("on", on);
      if (on) s.setAttribute("aria-current", "true"); else s.removeAttribute("aria-current");
    }
    document.querySelectorAll(".player.speaking").forEach((c) => c.classList.remove("speaking"));
    if (speaker && list) document.getElementById("player-" + list.voices[speaker].seat)?.classList.add("speaking");
  };

  const view: View = {
    line(line: VoiceLine, i: number, total: number) {
      show(line.frame);
      highlight(line.speaker);
      where.textContent = `Round ${line.round} · ${i + 1} of ${total}`;
      caption.textContent = `“${line.text}”`;
      promise.replaceChildren();
      promise.hidden = !line.promises?.length;
      if (line.promises?.length) {
        promise.append(el("b", "", "In the offer, not said aloud: "), line.promises.join(" · "));
      }
      bar.style.width = `${((i + 1) / total) * 100}%`;
      const next = playing[i + 1];
      if (next) void fetch(base + next.audio).catch(() => undefined); // in the cache when its turn comes
    },
    state(state: State) {
      const open = state !== "idle";
      dock.hidden = !open;
      controls.hidden = open;
      document.body.classList.toggle("listening", open);
      strip.hidden = open || !list;
      pauseBtn.textContent = state === "paused" ? "Resume" : "Pause";
      pauseBtn.hidden = skipBtn.hidden = state === "ended";
      againBtn.hidden = allAgainBtn.hidden = state !== "ended";
      dock.classList.toggle("paused", state === "paused");
      if (!open) highlight(null);
    },
    ending() {
      if (!list) return;
      show(list.ending.frame);
      highlight(null);
      where.textContent = `Round ${list.ending.round}`;
      caption.textContent = list.ending.text;
      promise.hidden = true;
      againBtn.focus({ preventScroll: true });
    },
    failed() {
      note.textContent = "The audio could not be loaded. The replay works as usual.";
      note.hidden = false;
    },
  };
  let playing: VoiceLine[] = [];
  const player: ListenPlayer = new ListenPlayer({
    play: (file) => sound.play(base + file),
    pause: () => sound.pause(),
    resume: () => sound.resume(),
    stop: () => sound.stop(),
  }, view);
  const sound = new AudioSound(() => player.lineEnded(), () => player.fail());

  function start(version: Version): void {
    if (!list) return;
    note.hidden = true;
    playing = linesFor(list, version);
    player.start(playing); // in the tap itself: phones refuse to start audio later
    if (player.state !== "playing") return;
    pauseBtn.focus({ preventScroll: true });
    const board = document.getElementById("board")!.getBoundingClientRect();
    if (board.top < 0 || board.bottom > innerHeight - dock.offsetHeight) {
      const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
      layout.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
    }
  }

  async function replayChanged(): Promise<void> {
    player.stop();
    list = null;
    strip.hidden = true;
    note.hidden = true;
    const url = viewer.url;
    const voices = url ? VOICES[url] : undefined;
    if (!voices) return;
    try {
      const r = await fetch(voices);
      const doc: unknown = r.ok ? await r.json() : null;
      if (viewer.url !== url || !isAudioList(doc)) return;
      list = doc;
    } catch { return; } // no voices: the replay works without the buttons
    base = voices.slice(0, voices.lastIndexOf("/") + 1);
    const all = linesFor(list, "full");
    const offers = all.filter((x) => x.kind === "propose").length;
    listenBtn.textContent = `▶ Listen (${aboutMinutes(linesFor(list, "short"))})`;
    allBtn.textContent = `Hear all ${offers} offers (${aboutMinutes(all)})`;
    allAgainBtn.textContent = `Hear all ${offers} offers`;
    who.replaceChildren(...Object.entries(list.voices).map(([speaker, v]) => {
      const s = el("span", "listen-speaker");
      s.dataset.speaker = speaker;
      const badge = el("span", "pb", "P" + v.seat);
      badge.dataset.p = String(v.seat);
      s.append(badge, nameOf(speaker));
      return s;
    }));
    strip.hidden = false;
  }

  document.addEventListener("handel:replay", () => void replayChanged());
  // Someone moved the board themselves: wait for them. Resume goes back to the line.
  document.addEventListener("handel:frame", (e) => {
    if ((e as CustomEvent<number>).detail !== wantedFrame) player.pause();
  });
  // While listening, space and the right arrow belong to Listen, not to the viewer's playback.
  document.addEventListener("keydown", (e) => {
    if (player.state === "idle" || (e.target as Element).closest("input, select, textarea")) return;
    if (e.key === "Escape") player.stop();
    else if (e.key === "ArrowRight" && player.state !== "ended") player.skip();
    else if (e.key === " ") {
      e.stopImmediatePropagation();
      if ((e.target as Element).closest("button, a")) return; // the focused button takes the key
      player.toggle();
    } else return;
    e.preventDefault();
    e.stopImmediatePropagation();
  }, true);
  void replayChanged();
}

if (window.HandelViewer) setUp(window.HandelViewer);
