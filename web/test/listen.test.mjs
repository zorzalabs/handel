// Listen mode without a browser: which lines each version plays, and the order the player goes through
// them (src/listen/playlist.ts and player.ts), with a pretend sound instead of audio.
import { test, mock } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const bundle = await build({
  stdin: { contents: 'export * from "./playlist"; export * from "./player";', resolveDir: fileURLToPath(new URL("../src/listen", import.meta.url)), loader: "ts" },
  bundle: true, format: "esm", write: false,
});
const { linesFor, isAudioList, duration, aboutMinutes, gapAfter, GAP_MS, ROUND_GAP_MS, ListenPlayer } =
  await import("data:text/javascript;base64," + Buffer.from(bundle.outputFiles[0].contents).toString("base64"));
const VOICES = new URL("../../viewer/voices/", import.meta.url);
const list = JSON.parse(readFileSync(new URL("kielce.json", VOICES), "utf8"));
const short = linesFor(list, "short");

/** A player with a sound that only takes notes. */
function setUp(play = () => Promise.resolve()) {
  const log = [];
  const player = new ListenPlayer(
    { play: (url) => { log.push("play " + url); return play(url); }, pause: () => log.push("pause"),
      resume: () => { log.push("resume"); return Promise.resolve(); }, stop: () => log.push("stop") },
    { line: (x, i, n) => log.push(`show ${x.id} ${i + 1}/${n}`), state: (s) => log.push("state " + s),
      ending: () => log.push("ending"), failed: () => log.push("failed") });
  return { player, log, played: () => log.filter((x) => x.startsWith("play ")).map((x) => x.slice(5)) };
}
const tick = () => new Promise((r) => setImmediate(r));

test("the short version is rounds 3, 24, 29 and 30, offer then refusal, in about a minute", () => {
  assert.deepEqual(short.map((x) => [x.round, x.speaker]),
    [3, 24, 29, 30].flatMap((r) => [[r, "opus"], [r, "sonnet"]]));
  assert.ok(duration(short) > 55 && duration(short) < 70, `${duration(short)} s`);
  assert.equal(aboutMinutes(short), "1 min");
});

test("the full version is every line, in replay order", () => {
  const all = linesFor(list, "full");
  assert.equal(all.length, 28);
  assert.equal(all.filter((x) => x.kind === "propose").length, 14);
  assert.ok(all.every((x, i) => i === 0 || x.frame > all[i - 1].frame));
  assert.ok(all.every((x) => existsSync(new URL(x.audio, VOICES))));
});

test("only a real audio list is accepted", () => {
  assert.ok(isAudioList(list));
  for (const bad of [null, {}, [], "x", { ...list, format: "other/1" }, { ...list, lines: [] }, { ...list, ending: undefined }]) assert.ok(!isAudioList(bad));
});

test("the pause is longer between rounds than inside one", () => {
  assert.equal(gapAfter(short, 0), GAP_MS);
  assert.equal(gapAfter(short, 1), ROUND_GAP_MS);
  assert.equal(gapAfter(short, short.length - 1), ROUND_GAP_MS);
});

test("plays every line once, in order, then shows the ending", () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    for (const lines of [short, linesFor(list, "full")]) {
      const { player, log, played } = setUp();
      player.start(lines);
      for (let i = 0; i < lines.length; i++) {
        assert.equal(player.current.id, lines[i].id);
        player.lineEnded();
        player.lineEnded(); // a second report changes nothing
        mock.timers.tick(gapAfter(lines, i) - 1);
        assert.equal(played().length, i + 1, "the next line waits for the pause");
        mock.timers.tick(1);
      }
      assert.deepEqual(played(), lines.map((x) => x.audio));
      assert.deepEqual(log.slice(-3), ["stop", "state ended", "ending"]);
    }
  } finally { mock.timers.reset(); }
});

test("pause and resume keep the place, also in the gap between two lines", () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const { player, log, played } = setUp();
    player.start(short);
    player.pause();
    assert.equal(player.state, "paused");
    player.resume();
    assert.deepEqual(log.slice(-3), ["state playing", `show ${short[0].id} 1/8`, "resume"]);
    player.lineEnded();
    player.pause();
    mock.timers.tick(5000);
    assert.equal(played().length, 1, "nothing starts while paused");
    player.toggle();
    assert.deepEqual(played(), [short[0].audio, short[1].audio]);
  } finally { mock.timers.reset(); }
});

test("skip goes to the next line, and after the last one to the ending", () => {
  const { player, log, played } = setUp();
  player.start(short);
  player.pause();
  for (let i = 1; i < short.length; i++) player.skip();
  assert.deepEqual(played(), short.map((x) => x.audio));
  player.skip();
  assert.equal(log.at(-1), "ending");
  player.skip();
  player.toggle();
  assert.equal(player.state, "ended");
});

test("audio that cannot be played closes Listen and says so, once", async () => {
  const { player, log } = setUp(() => Promise.reject(new DOMException("404", "NotSupportedError")));
  player.start(short);
  player.fail(); // the audio element reports the same problem too
  await tick();
  assert.equal(player.state, "idle");
  assert.equal(log.filter((x) => x === "failed").length, 1);
});

test("a browser that wants another tap gets a pause, and a skipped line's late error is ignored", async () => {
  const a = setUp(() => Promise.reject(new DOMException("tap", "NotAllowedError")));
  a.player.start(short);
  await tick();
  assert.equal(a.player.state, "paused");
  let n = 0;
  const b = setUp(() => (n++ === 0 ? Promise.reject(new DOMException("late", "NotSupportedError")) : Promise.resolve()));
  b.player.start(short);
  b.player.skip();
  await tick();
  assert.equal(b.player.state, "playing");
  assert.ok(!b.log.includes("failed"));
});
