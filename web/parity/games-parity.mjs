// Node check: the TypeScript engine, bots and RL agent replay the Python reference games exactly.
//
//   node parity/games-parity.mjs public/models/handel_rl_final.bin <games.json.gz>
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import * as lib from "../dist/handel.mjs";
import { checkGames, speed } from "./games.mjs";

const [weightsPath, gamesPath] = process.argv.slice(2);
const ref = JSON.parse(gunzipSync(readFileSync(gamesPath)).toString("utf8"));
const policy = lib.Policy.fromBytes(readFileSync(weightsPath));
const report = checkGames(ref, lib, policy);
report.speed = [speed(lib, policy, ["heuristic", "heuristic", "heuristic", "heuristic"], 200),
  speed(lib, policy, ["rl", "heuristic", "heuristic", "heuristic"], 50)];
console.log(JSON.stringify(report, null, 2));
const ok = report.failure_count === 0 && report.games_identical === ref.games.length && report.rollouts_compared > 0;
if (!ok) console.error("game parity FAILED");
process.exit(ok ? 0 : 1);
