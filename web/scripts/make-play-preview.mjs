// Makes docs/play-preview.png (1280 x 640), the play page's social preview image: a crop of the page
// in the middle of a game (a bot turning down an offer, in its own words) next to the title, in the
// style of docs/social-preview.png. Takes the screenshot the play page test makes:
//
//   npm run test:play -- --screenshots ../results/web/screenshots
//   node scripts/make-play-preview.mjs [../results/web/screenshots/3-declined-offer.png]
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const web = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const shot = resolve(process.argv[2] ?? join(web, "../results/web/screenshots/3-declined-offer.png"));
const out = join(web, "../docs/play-preview.png");
const png = readFileSync(shot).toString("base64");

// The crop, in the screenshot's pixels (1440 x 900 at 2x): the board's centre (with the log) and the side column.
const CROP = { x: 440, y: 330, w: 2430, h: 1330 };
const W = 700, H = Math.round((CROP.h * W) / CROP.w);
const html = `<!doctype html><html><head><style>
  body { margin: 0; width: 1280px; height: 640px; background: #fcfcfb; font-family: -apple-system, "Segoe UI", Roboto, "DejaVu Sans", sans-serif; overflow: hidden; }
  .text { position: absolute; left: 56px; top: 130px; width: 460px; }
  h1 { font-size: 80px; margin: 0 0 28px; color: #0b0b0b; letter-spacing: -1px; }
  p { font-size: 29px; line-height: 40px; color: #52514e; margin: 0; }
  .ask { font-size: 32px; font-weight: 700; color: #2a78d6; margin-top: 26px; }
  .url { position: absolute; left: 56px; bottom: 48px; font-size: 22px; color: #7a7974; }
  .shot { position: absolute; right: 40px; top: ${(640 - H) / 2}px; width: ${W}px; height: ${H}px; overflow: hidden;
    border: 2px solid #cfcdc6; border-radius: 10px; }
  .shot div { width: ${W}px; height: ${H}px; background: url(data:image/png;base64,${png}) no-repeat;
    background-size: ${(2880 * W) / CROP.w}px auto; background-position: -${(CROP.x * W) / CROP.w}px -${(CROP.y * W) / CROP.w}px; }
</style></head><body>
  <div class="text"><h1>Play Handel</h1>
    <p>Trade, haggle and build against a self-play RL agent and bots that tell you why they said no.</p>
    <p class="ask">Can you beat the RL agent?</p></div>
  <div class="url">zorzalabs.github.io/handel/play</div>
  <div class="shot"><div></div></div>
</body></html>`;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 640 } });
await page.setContent(html);
await page.screenshot({ path: out });
await browser.close();
console.log(`${out} 1280x640`);
