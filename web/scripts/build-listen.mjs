// Builds Listen mode (src/listen) into viewer/listen.js, which viewer/index.html loads. The built file
// is not committed: without it the viewer works as before, only without the Listen buttons.
//
//   node scripts/build-listen.mjs [--dev]
import { build } from "esbuild";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const web = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const out = resolve(web, "..", "viewer", "listen.js");
const dev = process.argv.includes("--dev");

await build({
  entryPoints: [join(web, "src/listen/main.ts")],
  outfile: out, bundle: true, format: "iife", target: "es2022", minify: !dev, sourcemap: dev ? "inline" : false, logLevel: "warning",
});
console.log(`listen mode -> ${out}`);
