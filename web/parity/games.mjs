// Replays the Python reference games (`python -m handel.rl.web_export games`) with the TypeScript
// engine, bots and RL agent, and compares them event by event: dice, cards, every decision and the
// final result. Shared by the Node check (games-parity.mjs) and the browser check (worker.mjs).

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

/** `lib` is the built module (dist/handel.mjs), `policy` a loaded `Policy`. Returns a report; `failures` empty when all match. */
export function checkGames(ref, lib, policy) {
  const { BOARD, PyRandom, RLAgent, botSeed, makeBot, playGame, rolloutWinner } = lib;
  const failures = [];
  let failureCount = 0;
  const fail = (what, detail) => { failureCount++; if (failures.length < 20) failures.push({ what, ...detail }); };

  // 1. Python's random module
  for (const r of ref.random) {
    const rng = new PyRandom(BigInt(r.seed));
    const got = {
      random: Array.from({ length: 50 }, () => rng.random()),
      getrandbits: [1, 3, 8, 16, 31, 32, 0, 5].map((k) => rng.getrandbits(k)),
      randbelow: [1, 2, 3, 6, 7, 16, 100, 1000].map((n) => rng.randbelow(n)),
      shuffle: (() => { const x = Array.from({ length: 20 }, (_, i) => i); rng.shuffle(x); return x; })(),
      after: rng.random(),
    };
    for (const k of Object.keys(got)) if (!same(got[k], r[k])) fail(`random ${k}`, { seed: r.seed });
  }

  // 2. The board
  for (const b of ref.board) {
    const s = BOARD[b.index];
    const got = { index: s.index, name: s.name, kind: s.kind, group: s.group, price: s.price, rents: [...s.rents], house_cost: s.houseCost, tax: s.tax };
    if (!same(got, b)) fail("board", { got, want: b });
  }

  // 3. Whole games
  let events = 0, identical = 0, rlGames = 0, rlIdentical = 0, rlDecisions = 0, rolloutsCompared = 0;
  const t0 = performance.now();
  for (const g of ref.games) {
    const agents = g.lineup.map((name, i) => (name === "rl" ? new RLAgent(policy, botSeed(g.seed, i), "rl") : makeBot(name, botSeed(g.seed, i))));
    // Monte Carlo rollouts from positions in the game: the same winners as Python's.
    const wanted = new Map((g.rollouts ?? []).map((r) => [r.round, r]));
    const onRound = wanted.size ? (s) => {
      const want = wanted.get(s.round);
      if (!want) return;
      wanted.delete(s.round);
      const winners = want.winners.map((_, i) => rolloutWinner(s, i));
      rolloutsCompared += winners.length;
      if (s.turn !== want.turn || !same(winners, want.winners)) {
        fail("rollouts", { lineup: g.lineup, seed: g.seed, round: s.round, got: winners, want: want.winners });
      }
    } : undefined;
    const { result, state } = playGame(agents, g.seed, undefined, true, undefined, onRound);
    for (const r of wanted.values()) fail("rollouts", { lineup: g.lineup, seed: g.seed, round: r.round, missing: true });
    const hasRl = g.lineup.includes("rl");
    if (hasRl) { rlGames++; rlDecisions += agents.filter((a) => a instanceof RLAgent).reduce((t, a) => t + a.decisions, 0); }
    events += state.log.length;
    let k = -1;
    const len = Math.max(state.log.length, g.log.length);
    for (let i = 0; i < len; i++) if (!same(state.log[i], g.log[i])) { k = i; break; }
    if (k >= 0) {
      fail("game log", { lineup: g.lineup, seed: g.seed, event: k, got: state.log[k] ?? null, want: g.log[k] ?? null, before: g.log[k - 1] ?? null });
    } else if (!same(result, g.result)) {
      fail("game result", { lineup: g.lineup, seed: g.seed, got: result, want: g.result });
    } else {
      identical++;
      if (hasRl) rlIdentical++;
    }
  }
  const seconds = (performance.now() - t0) / 1000;
  return {
    random_seeds: ref.random.length, board_spaces: ref.board.length,
    games: ref.games.length, games_identical: identical, rl_games: rlGames, rl_games_identical: rlIdentical,
    rl_decisions: rlDecisions, events_compared: events, rollouts_compared: rolloutsCompared,
    seconds_with_logging: +seconds.toFixed(2), python_seconds_with_logging: +ref.python_seconds.toFixed(2),
    failure_count: failureCount, failures,
  };
}

/** Games per second without logging: `lineup` played on seeds 0..n-1. */
export function speed(lib, policy, lineup, n) {
  const { RLAgent, botSeed, makeBot, playGame } = lib;
  const t0 = performance.now();
  let turns = 0;
  for (let seed = 0; seed < n; seed++) {
    const agents = lineup.map((name, i) => (name === "rl" ? new RLAgent(policy, botSeed(seed, i)) : makeBot(name, botSeed(seed, i))));
    turns += playGame(agents, seed).result.turns;
  }
  const s = (performance.now() - t0) / 1000;
  return { lineup: lineup.join(","), games: n, games_per_second: +(n / s).toFixed(1), ms_per_game: +((1000 * s) / n).toFixed(2), turns_per_game: Math.round(turns / n) };
}
