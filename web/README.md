# Handel in the browser

A TypeScript port of the Handel engine, the bots and the RL agent, so games can run entirely in a
web page with no server. It has to behave exactly like the Python code: the same seed gives the same
dice, cards and decisions, and the RL agent picks the same moves.

* `src/engine/`: the rules (`handel/engine`), Python's random number generator, and the game loop (`handel/runner.py`)
* `src/bots/`: `random`, `always_buy`, `heuristic` and `heuristic_notrade` (`handel/bots`)
* `src/rl/`: the RL agent as tournaments play it (`RLSeat`, the most likely action, trade mode `full`):
  observation, action space, trade candidates and a hand-written forward pass of the policy network
* `public/models/handel_rl_final.bin`: the network's weights, written from `models/handel_rl_final.pt`
  by `python -m handel.rl.web_export weights` (a Python test checks the two still match)
* `src/play/` and `play/`: the play page (https://zorzalabs.github.io/handel/play/), one human seat
  against the RL agent and bots. `game.ts` is the game model (tested in Node), `main.ts` the page, `voice.ts` the bots'
  lines when they answer a trade (built from their actual valuation), `daily.ts` the daily challenge,
  `results.ts` the end screen and local stats, `winprob.worker.ts` the win-probability rollouts. Games are
  saved in the browser as seed + seats + your moves.
* `src/llm/`: the LLM player (`handel/llm`), with the same prompts, reply parsing, retries and
  negotiation format, calling OpenRouter from the browser with the player's own key (`client.ts`)
* `src/listen/`: Listen mode of the replay viewer. `playlist.ts` picks the lines, `player.ts` plays them in
  order (both tested in Node), `main.ts` is the page part. `npm run build:listen` bundles them into
  `viewer/listen.js` (not committed)
* `src/engine/rollout.ts`: Monte Carlo win probabilities, the method behind the replay site's chart
  (`handel/fairvalue.py`); the chart itself is `viewer/winchart.js`, shared by both pages
* `parity/`: the checks against Python (below), and a bare test page that runs them in a Web Worker
* `check-site.mjs`: a smoke test of the whole site as the Pages workflow builds it (the play page with
  `scripts/build-play.mjs`, then `scripts/build_pages.py`), in headless Chromium
* `scripts/make-play-preview.mjs`: the play page's social preview image (`docs/play-preview.png`), from a
  screenshot the page test takes

## Listen mode

```bash
cd web && npm run build:listen               # -> ../viewer/listen.js
npm run serve:viewer                         # the viewer, also for a phone on the same Wi-Fi
npm run test:listen                          # both versions, phone sizes and missing files in headless
                                             # Chromium (add `-- webkit` for Safari's engine)
```

## The play page

```bash
cd web && npm run build:play                 # -> dist/play
python3 -m http.server 8768 --directory dist/play
npm test                                     # the game model in Node
npm run test:play                            # whole games through the page in headless Chromium,
                                             # at desktop size and on a phone-sized touch screen
npm run test:llm                             # LLM opponents against a mocked OpenRouter
npm run test:same                            # the page must match the last release (--tag): screenshots,
                                             # HTML, saved games and stats at 14 points of play
```

On GitHub Pages the page is built in CI by the Pages workflow and served at `/play/`; the built
files are never committed.

Links: `?daily=N` opens daily challenge N (one game a day for everyone, numbered from Dec 17, 2026, UTC, launch day;
`?seed=N&seats=you,rl,heuristic,heuristic` opens a given game at a given table (seat kinds: `you`, `rl`,
`heuristic`, `heuristic_notrade`, `always_buy`, `random`; 2 to 6 players, the RL agent at tables of up to 4).

LLM opponents are offered in the setup dialog's free play (seat kind `llm:<OpenRouter model id>` in links,
e.g. `llm:anthropic/claude-haiku-5.5`). Their code (`src/play/llm.ts`, built into `llm.js`) is loaded the
first time the setup dialog opens, or at once for a saved game or a link with LLM seats, so a visitor who
only plays the default game does not download it. Players use their own OpenRouter key, kept only in the
page's memory (never in localStorage or sessionStorage, which every site on the same github.io origin can
read), sent only to openrouter.ai, with a spending limit per game. A management key (which cannot make
chat calls) is named as such, with a request for a normal API key.
LLM decisions are saved with the game, so a reload replays them without new calls. A call that fails
or times out lets the heuristic bot make that decision; daily challenges never have LLM seats.

## Checks against Python

Python records reference data, the TypeScript code must reproduce it. CI runs this on every push.

```bash
cd web && npm ci && npm run build
uv run python -m handel.rl.web_export states ../models/handel_rl_final.pt /tmp/parity/states.json.gz
uv run python -m handel.rl.web_export games ../models/handel_rl_final.pt /tmp/parity/games.json.gz
uv run python -m handel.llm.web_export /tmp/parity/llm-games.json.gz
npm run parity:policy -- /tmp/parity/states.json.gz    # same action as numpy on 1,000 decision states
npm run parity:games -- /tmp/parity/games.json.gz      # 270 games identical event by event, 70 with the RL agent,
                                                       # and Monte Carlo rollouts with the same winners
npm run parity:llm -- /tmp/parity/llm-games.json.gz   # LLM player: every prompt and move the same as Python's
                                                       # in 12 games with scripted model replies (some invalid)
npm run parity:browser -- /tmp/parity                  # both again in headless Chromium, in a Web Worker
```

The policy check allows the log probabilities to differ from numpy's by at most 1e-4 (numpy sums in
float32, the TypeScript code in float64) and requires the same action on every state.
