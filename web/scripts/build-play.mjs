// Builds the play page into dist/play: the page, its styles (the replay viewer's plus its own), the
// shared win-probability chart, the bundled game code, the rollout worker, the policy weights and the
// social preview image (docs/play-preview.png, made by make-play-preview.mjs). scripts/build_pages.py
// puts it at /play/ on the site.
//
//   node scripts/build-play.mjs [--dev]
import { build } from "esbuild";
import { copyFileSync, mkdirSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const web = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repo = resolve(web, "..");
const out = join(web, "dist", "play");
const dev = process.argv.includes("--dev");

rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, "models"), { recursive: true });
await build({
  entryPoints: { play: join(web, "src/play/main.ts"), winprob: join(web, "src/play/winprob.worker.ts") },
  outdir: out, bundle: true, format: "esm", target: "es2022", minify: !dev, sourcemap: dev, logLevel: "warning",
});
const copies = [
  [join(web, "play/index.html"), "index.html"],
  [join(web, "play/play.css"), "play.css"],
  [join(repo, "viewer/style.css"), "viewer.css"],
  [join(repo, "viewer/winchart.js"), "winchart.js"],
  [join(web, "public/models/handel_rl_final.bin"), "models/handel_rl_final.bin"],
  [join(repo, "docs/play-preview.png"), "social-preview.png"],
];
for (const [from, to] of copies) copyFileSync(from, join(out, to));
console.log(`play page -> ${out}`);
