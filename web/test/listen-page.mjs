// Listen mode in a real browser, with the real audio: both versions from start to end (sped up), the
// captions and buttons at phone sizes, pause, skip and close, and what happens when files are missing.
//
//   npm run test:listen                     headless Chromium
//   npm run test:listen -- webkit           WebKit, the engine of Safari (npx playwright install webkit)
import { readFileSync } from "node:fs";
import * as playwright from "playwright";
import { serveViewer } from "../scripts/serve-viewer.mjs";

const engine = process.argv[2] ?? "chromium";
const list = JSON.parse(readFileSync(new URL("../../viewer/voices/kielce.json", import.meta.url), "utf8"));
const short = list.lines.filter((x) => list.short_rounds.includes(x.round));
const fileName = (x) => x.audio.split("/").pop();
const PHONE = { width: 375, height: 667 };
const LISTEN = ".listen-start .btn:nth-child(1)", ALL = ".listen-start .btn:nth-child(2)";
const PAUSE = ".listen-buttons .btn:nth-child(1)", SKIP = ".listen-buttons .btn:nth-child(2)", ALL_AGAIN = ".listen-buttons .btn:nth-child(4)";

const problems = [];
const check = (ok, what) => { if (!ok) problems.push(what); };
const server = await serveViewer();
const browser = await playwright[engine].launch();

async function open({ size = PHONE, game = "kielce", block = null, rate = 1 } = {}) {
  const context = await browser.newContext({ viewport: size, hasTouch: true });
  const tab = await context.newPage();
  tab.requested = [];
  tab.on("pageerror", (e) => problems.push(`page error: ${e.message}`));
  tab.on("request", (r) => tab.requested.push(r.url()));
  if (block) await tab.route(block, (r) => r.fulfill({ status: 404 }));
  await tab.addInitScript((speed) => { // note what is played, and play it faster
    const play = HTMLMediaElement.prototype.play;
    window.__played = [];
    HTMLMediaElement.prototype.play = function () {
      window.__audio = this;
      window.__played.push(this.src.split("/").pop());
      this.playbackRate = speed;
      return play.call(this);
    };
  }, rate);
  await tab.goto(`http://127.0.0.1:${server.port}/?game=${game}`);
  await tab.waitForFunction(() => document.getElementById("frame-label").textContent.trim() !== "");
  await tab.waitForTimeout(250);
  return tab;
}
const look = (tab) => tab.evaluate(() => {
  const q = (s) => document.querySelector(s);
  return {
    open: !q(".listen-dock").hidden, controls: !q(".controls").hidden, where: q(".listen-where").textContent,
    caption: q(".listen-caption").textContent, promise: q(".listen-promise").hidden ? "" : q(".listen-promise").textContent,
    speaker: q(".listen-speaker.on")?.dataset.speaker, card: q(".player.speaking")?.id, frame: Number(q("#scrubber").value),
    sounding: !!window.__audio && !window.__audio.paused && window.__audio.currentTime > 0,
  };
});
/** Everything a listener needs is on the screen and not covered. */
const hidden = (tab) => tab.evaluate(() => [".listen-caption", ".listen-promise", ".listen-buttons .btn:nth-child(1)",
  ".listen-buttons .btn:nth-child(2)", ".listen-close", ".listen-dock a"].filter((s) => {
  const e = document.querySelector(s);
  if (e.hidden) return false;
  const r = e.getBoundingClientRect();
  const inside = r.top >= 0 && r.left >= 0 && r.bottom <= innerHeight + 0.5 && r.right <= innerWidth + 0.5;
  return !inside || !e.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
}));
const stepWorks = async (tab) => {
  const before = Number(await tab.inputValue("#scrubber"));
  await tab.tap("#btn-fwd");
  return Number(await tab.inputValue("#scrubber")) === before + 1;
};

async function wholeVersions() {
  const tab = await open({ rate: 8 });
  check(!tab.requested.some((u) => u.endsWith(".mp3")), "audio was loaded before anyone tapped");
  check((await tab.evaluate(() => window.__played.length)) === 0, "something played before anyone tapped");
  for (const [name, button, lines] of [["short", LISTEN, short], ["full", ALL_AGAIN, list.lines]]) {
    await tab.evaluate(() => { window.__played.length = 0; });
    await tab.tap(button);
    const seen = [];
    for (let now = await look(tab), t0 = Date.now(); now.speaker && Date.now() - t0 < 90000; now = await look(tab)) {
      if (seen.at(-1)?.where !== now.where) seen.push(now);
      await tab.waitForTimeout(40);
    }
    check(seen.length === lines.length, `${name}: ${seen.length} lines shown instead of ${lines.length}`);
    lines.forEach((x, i) => {
      const s = seen[i] ?? {};
      check(s.caption === `“${x.text}”`, `${name}, ${x.id}: caption is ${s.caption}`);
      check(s.frame === x.frame, `${name}, ${x.id}: board at frame ${s.frame} instead of ${x.frame}`);
      check(s.speaker === x.speaker && s.card === "player-" + list.voices[x.speaker].seat, `${name}, ${x.id}: ${s.speaker} is highlighted`);
      check(x.promises ? s.promise.includes("not said aloud") && s.promise.includes(x.promises[0]) : !s.promise, `${name}, ${x.id}: promise shown as "${s.promise}"`);
    });
    const played = await tab.evaluate(() => window.__played);
    check(JSON.stringify(played) === JSON.stringify(lines.map(fileName)), `${name}: played ${played}`);
    const end = await look(tab);
    check(end.caption === list.ending.text && end.frame === list.ending.frame, `${name}: ends with "${end.caption}" at frame ${end.frame}`);
  }
  await tab.context().close();
}

async function fits(size) {
  const tab = await open({ size });
  await tab.tap(ALL);
  await tab.waitForTimeout(900); // the page scrolls to the board
  for (let i = 0; i < list.lines.length; i++) {
    const out = await hidden(tab);
    check(!out.length, `${size.width}x${size.height}, ${list.lines[i].id}: not fully visible: ${out}`);
    if (i < list.lines.length - 1) await tab.tap(SKIP);
  }
  check(await tab.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${size.width}x${size.height}: the page scrolls sideways`);
  await tab.context().close();
}

async function buttons() {
  const tab = await open();
  await tab.tap(LISTEN);
  await tab.waitForFunction(() => window.__audio?.currentTime > 0.3);
  await tab.tap(PAUSE);
  const at = await tab.evaluate(() => window.__audio.currentTime);
  await tab.waitForTimeout(600);
  let s = await look(tab);
  check(!s.sounding && s.where.includes("1 of 8"), "pause does not hold the line");
  await tab.tap(PAUSE);
  await tab.waitForTimeout(400);
  check((await look(tab)).sounding && await tab.evaluate((t) => window.__audio.currentTime > t, at), "resume does not go on from the same place");
  await tab.tap(SKIP);
  await tab.waitForFunction(() => window.__audio.currentTime > 0.1);
  check((await look(tab)).where.includes("2 of 8"), "skip does not go to the next line");
  await tab.evaluate(() => document.querySelector(".moment").click());
  await tab.waitForTimeout(200);
  check(!(await look(tab)).sounding, "moving the board by hand does not pause");
  await tab.tap(PAUSE);
  await tab.waitForTimeout(400);
  s = await look(tab);
  check(s.sounding && s.frame === short[1].frame, "resume does not go back to the line's moment");
  await tab.tap(".listen-close");
  await tab.waitForTimeout(200);
  s = await look(tab);
  check(!s.open && s.controls && !s.sounding && !s.card, "close does not bring the normal controls back");
  check(await stepWorks(tab), "the replay's own buttons do not work after Listen");
  await tab.tap(LISTEN);
  await tab.evaluate(() => document.querySelectorAll(".game-open")[1].click());
  await tab.waitForTimeout(900);
  s = await look(tab);
  check(!s.open && !s.sounding && await tab.locator(".listen-start").isHidden(), "another replay does not end Listen");
  await tab.context().close();
}

async function missingFiles() {
  let tab = await open({ block: "**/*.mp3" });
  await tab.tap(LISTEN);
  await tab.waitForSelector(".listen-note:not([hidden])", { timeout: 5000 }).catch(() => check(false, "no message when the audio is missing"));
  check(!(await look(tab)).open && await stepWorks(tab), "the replay does not work after the audio failed");
  await tab.context().close();
  tab = await open({ block: "**/kielce.json" });
  check(await tab.locator(".listen-start").isHidden() && await stepWorks(tab), "without the audio list: buttons shown, or the replay is broken");
  await tab.context().close();
  tab = await open({ block: "**/listen.js" });
  check(await tab.locator(".listen-start").count() === 0 && await stepWorks(tab), "without listen.js the replay is broken");
  await tab.context().close();
  tab = await open({ game: "sold" });
  check(await tab.locator(".listen-start").isHidden(), "a replay without voices has Listen buttons");
  await tab.context().close();
}

try {
  await Promise.all([wholeVersions(), buttons(), missingFiles(),
    ...[[320, 568], [375, 667], [390, 664], [412, 915], [667, 375], [1280, 800]].map(([width, height]) => fits({ width, height }))]);
} catch (e) {
  problems.push(`test crashed: ${e.message}`);
} finally {
  await browser.close();
  server.close();
}
if (problems.length) {
  console.error(`Listen mode test FAILED in ${engine} (${problems.length}):\n- ` + problems.join("\n- "));
  process.exit(1);
}
console.log(`Listen mode test passed in ${engine}: both versions, six screen sizes, buttons and missing files`);
