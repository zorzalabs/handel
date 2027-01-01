// Plays a list of voice lines one after another: start, pause, skip, stop. It knows nothing about the
// page. The sound and the view are passed in, so Node can test the order of things without audio.
import { gapAfter, type VoiceLine } from "./playlist";

export type State = "idle" | "playing" | "paused" | "ended";

export interface Sound {
  /** Start a file from the beginning. Rejects if it cannot be played. */
  play(url: string): Promise<void>;
  pause(): void;
  resume(): Promise<void>;
  stop(): void;
}

export interface View {
  line(line: VoiceLine, index: number, total: number): void;
  state(state: State): void;
  ending(): void;
  failed(): void;
}

export class ListenPlayer {
  state: State = "idle";
  private lines: VoiceLine[] = [];
  private index = 0;
  private gap: ReturnType<typeof setTimeout> | undefined;
  private betweenLines = false;
  /** Goes up with every line started, so a late answer for an older line is ignored. */
  private turn = 0;

  constructor(private sound: Sound, private view: View) {}

  get current(): VoiceLine | undefined { return this.lines[this.index]; }

  start(lines: VoiceLine[]): void {
    this.lines = lines;
    this.enter(0);
  }

  toggle(): void {
    if (this.state === "playing") this.pause();
    else if (this.state === "paused") this.resume();
  }

  pause(): void {
    if (this.state !== "playing") return;
    clearTimeout(this.gap);
    this.sound.pause();
    this.set("paused");
  }

  resume(): void {
    if (this.state !== "paused") return;
    if (this.betweenLines) { this.enter(this.index + 1); return; }
    this.set("playing");
    this.view.line(this.lines[this.index], this.index, this.lines.length); // the board may have moved on
    this.watch(this.sound.resume());
  }

  skip(): void {
    if (this.state === "playing" || this.state === "paused") this.enter(this.index + 1);
  }

  stop(): void {
    if (this.state === "idle") return;
    this.halt();
    this.set("idle");
  }

  /** The sound reports that the current file has played to its end. */
  lineEnded(): void {
    if (this.state !== "playing" || this.betweenLines) return;
    this.betweenLines = true;
    this.gap = setTimeout(() => this.enter(this.index + 1), gapAfter(this.lines, this.index));
  }

  /** The sound reports that the current file cannot be played. */
  fail(): void {
    if (this.state !== "playing" && this.state !== "paused") return;
    this.halt();
    this.set("idle");
    this.view.failed();
  }

  private enter(i: number): void {
    clearTimeout(this.gap);
    this.betweenLines = false;
    if (i >= this.lines.length) {
      this.halt();
      this.set("ended");
      this.view.ending();
      return;
    }
    this.index = i;
    this.set("playing");
    this.view.line(this.lines[i], i, this.lines.length);
    this.watch(this.sound.play(this.lines[i].audio));
  }

  private watch(started: Promise<void>): void {
    const turn = ++this.turn;
    started.catch((e: unknown) => {
      if (turn !== this.turn || this.state !== "playing") return; // skipped, paused or closed meanwhile
      const name = e instanceof Error ? e.name : "";
      if (name === "NotAllowedError") this.pause(); // the browser wants another tap
      else if (name !== "AbortError") this.fail();
    });
  }

  private halt(): void {
    clearTimeout(this.gap);
    this.turn++;
    this.sound.stop();
  }

  private set(state: State): void {
    this.state = state;
    this.view.state(state);
  }
}
