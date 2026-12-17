// Web Worker: win probabilities by Monte Carlo rollouts (the same method as the replay site's chart),
// off the page's main thread. Messages are handled one at a time, in order.
import { fromSnapshot, type StateSnapshot } from "../engine/snapshot.js";
import { winProbabilities } from "../engine/rollout.js";

interface Request { round: number; snapshot: StateSnapshot; rollouts: number }

self.onmessage = (e: MessageEvent<Request>) => {
  const { round, snapshot, rollouts } = e.data;
  const t0 = performance.now();
  const p = winProbabilities(fromSnapshot(snapshot), rollouts);
  (self as unknown as Worker).postMessage({ round, p, ms: performance.now() - t0 });
};
