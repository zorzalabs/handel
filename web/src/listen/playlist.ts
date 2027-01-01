// What Listen mode plays: the lines of viewer/voices/<game>.json (written by scripts/make_voices.py),
// in order, as the short version or all of them. No DOM and no audio here, so Node can test it.

export interface VoiceLine {
  id: string;
  speaker: string;
  /** As the viewer counts them, from 1. */
  round: number;
  /** The replay frame this line belongs to. */
  frame: number;
  kind: "propose" | "counter" | "accept" | "reject";
  text: string;
  audio: string;
  seconds: number;
  /** Part of the offer's terms. The player never says them. */
  promises?: string[];
}

export interface AudioList {
  format: string;
  replay: string;
  /** Each speaker's voice, and their seat in the game (0 is P0). */
  voices: Record<string, { name: string; seat: number }>;
  short_rounds: number[];
  ending: { frame: number; round: number; text: string };
  lines: VoiceLine[];
}

export type Version = "short" | "full";

/** The pause after a line: longer when the next one is in another round. */
export const GAP_MS = 350;
export const ROUND_GAP_MS = 800;

export function isAudioList(x: unknown): x is AudioList {
  const list = x as AudioList | null;
  return !!list && list.format === "handel-voices/1" && Array.isArray(list.lines) && list.lines.length > 0
    && Array.isArray(list.short_rounds) && !!list.ending && !!list.voices;
}

export function linesFor(list: AudioList, version: Version): VoiceLine[] {
  return version === "full" ? list.lines : list.lines.filter((x) => list.short_rounds.includes(x.round));
}

export function gapAfter(lines: VoiceLine[], i: number): number {
  const next = lines[i + 1];
  return next && next.round === lines[i].round ? GAP_MS : ROUND_GAP_MS;
}

/** How long a version takes, pauses included, in seconds. */
export function duration(lines: VoiceLine[]): number {
  return lines.reduce((sum, x, i) => sum + x.seconds + gapAfter(lines, i) / 1000, 0);
}

/** "1 min", "4 min": rounded, for a button. */
export function aboutMinutes(lines: VoiceLine[]): string {
  return `${Math.max(1, Math.round(duration(lines) / 60))} min`;
}
