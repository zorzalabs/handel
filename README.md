# Handel

[![Tests](https://github.com/zorzalabs/handel/actions/workflows/tests.yml/badge.svg)](https://github.com/zorzalabs/handel/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green.svg)](LICENSE)

**LLM agents, bots and a self-play RL agent haggle over a property-trading board game. Who negotiates best?**

![A replayed game: Claude Opus, Sonnet and Haiku against a heuristic bot. Deals pause on the offer, the chat message and its Monte Carlo value.](docs/demo.gif)

## [▶ Watch a game in your browser](https://zorzalabs.github.io/handel/)

Four recorded games, no install and no API key: every offer, counteroffer, promise and bluff, each
player's reasoning, and a live win-probability chart.

## [▶ Play against the RL agent](https://zorzalabs.github.io/handel/play/)

Take a seat against the self-play RL agent and two heuristic bots, or pick your own table. It runs
entirely in your browser: no account, no API key, nothing to install, and it works on a phone.

* **Bots say why.** A bot that turns down your offer tells you in a line ("Not a chance, that finishes
  your Tulp set."), with its exact numbers one tap away. The RL agent shows the options it weighed.
* **A daily challenge.** One game a day, the same for everyone, with a result you can share.
* **The real thing.** The rules and the RL agent are a TypeScript port, checked against the Python
  engine in CI: the same games event by event, the same move on every recorded decision.

[![The play page: a bot explains why it turned down a trade, next to a live win-probability chart.](docs/play-preview.png)](https://zorzalabs.github.io/handel/play/)

## [▶ Play against Claude](https://zorzalabs.github.io/handel/play/)

In the same page, choose **New game → Free play** and put Claude Haiku, Sonnet or Opus (or any other
OpenRouter model) in a seat. Claude haggles with you in its own words, makes you offers, and the game
log shows its reasoning for every deal.

It needs your own [OpenRouter](https://openrouter.ai) API key; create one with a credit limit. The key
stays in the page's memory only (you enter it again after a reload) and is sent only to openrouter.ai.
The page stops calling at a limit you set per game. In the benchmark, a whole game cost about $0.04 per
Haiku seat, $0.50 per Sonnet seat and $1.40 per Opus seat. Daily challenges never have LLM seats.

**Or run games yourself, free and offline** (needs [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/zorzalabs/handel && cd handel
uv sync
uv run handel-play configs/bots_only.toml --seed 1    # four bots, no API key, about a second
```

## Best moments

Real lines from LLM players at the table, copied from the game logs. Each link opens the replay at
that moment.

**[Haiku sells a won game.](https://zorzalabs.github.io/handel/?game=sold)** In round 46 Haiku-b
has a 98% estimated chance to win. It sells two streets to the heuristic bot for 1,600 fl, and five
rounds later the bot is the one at 98%. When the bot comes back for Warszawa, Haiku-b sells that too:

> "Fair deal, thanks for the cash."
>
> Claude Haiku 5.5, [round 74](https://zorzalabs.github.io/handel/?game=sold&round=74). The bot bankrupts everyone.

**[Not at any price.](https://zorzalabs.github.io/handel/?game=station)** The RL agent wants
Haiku-a's Utrecht Centraal, which would give it all four stations.

> "Still no. Four stations at 180 rent each is too dangerous for me, whatever the price."
>
> Claude Haiku 5.5, [round 22](https://zorzalabs.github.io/handel/?game=station&round=22)

> "Deal. 400 fl is a solid price for Utrecht Centraal this late in the game."
>
> The same Haiku, [round 139](https://zorzalabs.github.io/handel/?game=station&round=139), 77
> negotiations later, taking an offer it had turned down again and again. It goes bankrupt three
> rounds later.

**[The Kraków siege.](https://zorzalabs.github.io/handel/?game=krakow)** The RL agent owns
Kraków, a mortgaged 330 fl street that Haiku-a wants, and asks mostly 1,000 to 1,500 fl for it. Over
33 negotiations it squeezes Haiku-a from a 700 fl "final offer" up to 1,000.

> "Kraków is mortgaged with a base price of 330. I'll pay 700 cash and cover the 10% fee. That's my final offer."
>
> Claude Haiku 5.5, [round 40](https://zorzalabs.github.io/handel/?game=krakow&round=40)

> "2000 is far too much for a mortgaged property. My final offer is 1000 fl cash for Kraków."
>
> The same Haiku, [round 84](https://zorzalabs.github.io/handel/?game=krakow&round=84), 30
> negotiations later. The RL agent accepts, and goes on to win.

**[Sonnet won't sell.](https://zorzalabs.github.io/handel/?game=kielce)** Opus needs Kielce to
complete a set, and asks Sonnet for it 14 times.

> "You have 0 cash; any rent could bankrupt you. Amsterdam Centraal plus 250 fl for Kielce keeps you alive, and the station pairs with your Utrecht Centraal."
>
> Claude Opus 5.5, [round 30](https://zorzalabs.github.io/handel/?game=kielce&round=30)

> "Not selling Kielce; it would complete Polder for P0 [Opus]."
>
> Claude Sonnet 5.5, same round. It goes bankrupt four rounds later, still holding Kielce.

You can also hear this argument: open the replay and press **Listen** ([how it works](#listen-mode)).
The AI voices were made with [elevenlabs.io](https://elevenlabs.io).

*Handel* means "trade" in both Polish and Dutch. The board is an original 40-space circuit of
11 Polish and 11 Dutch cities, with its own prices, rents and cards, and the currency is the
florin (fl). Players buy, build, go to jail, mortgage, and above all **trade with each other**:
a trade is a proposal plus up to three counteroffers, with public chat messages and promises
that are never enforced.

## Results at a glance

| Matchup (4 players, fair share 25%) | Win rate, 95% CI | Games |
|---|---|---|
| **RL agent** vs 3 heuristic bots | **57.2%** [55.9, 58.6] | 4,000 |
| Same, on 4,000 fresh games never used before | 56.2% [54.9, 57.6] | 4,000 |
| **RL agent** vs heuristic, heuristic without trading, always-buy | **64.6%** [62.3, 66.8] | 2,000 |
| **RL agent** vs 2 Claude Haiku 5.5 agents and a heuristic bot | **60.3%** [48.4, 71.4] | 63 |

Every seed is played in every seat rotation, and intervals are bootstrapped over seeds. The Claude
match is a small paid showcase (EUR 2.93), so its interval is wide. In it, Haiku won 14.3% and
6.3%, and the heuristic bot 19.0%.

The RL agent is a 1.2 MB network trained on a laptop CPU in about 19 hours, with no GPU and no API
calls. Almost all of its edge comes from trading: learning to propose its own deals is worth
**+17 points** of win rate on its own.

## What's inside

* **A fast, deterministic game engine.** 10,000 bot games in under a minute, and every game can be
  rebuilt exactly from its event log. A property test checks that the legal-move generator and
  the validator agree on every position.
* **LLM players over OpenRouter.** They read the board as text and answer each decision in JSON.
  Illegal moves get one retry with the reason; tokens, cost and illegal-move rate are tracked
  per seat, and prompt caching cut the cost of a game by about a third.
* **Real negotiation.** Proposals, counteroffers, free-text messages and promises, all logged as
  threads.
* **Monte Carlo fair value.** Every offer is priced by what it does to each player's chance of
  winning, using paired rollouts (same dice in every world) for about ±1.5 points of error, plus
  the cash adjustment that would have made the deal fair.
* **Tournaments that survive crashes and protect your wallet.** Seat rotation, a prompt-hash reply
  cache (an interrupted game replays for free), and a hard euro budget that holds across restarts.
* **Statistics done properly.** Win rates and head-to-head records with confidence intervals
  bootstrapped over seeds, and trade-quality metrics: did a player accept the good offers and
  refuse the bad ones?
* **A self-play RL agent.** PPO, action masking and a league of past versions, written from scratch
  in PyTorch, that plugs into the same agent interface as the bots and the LLMs.
* **A replay viewer.** A static web page with the board, the chat, each player's reasoning and a
  win-probability chart, with no spoilers.

## The RL agent

![The RL agent (P3) against three bots: after offers of 650 and 800 fl are refused, it swaps Haarlem for Eindhoven plus 140 fl, worth +81 points of win probability to it. Its three most likely options and its value estimate are shown next to each of its offers.](docs/rl_demo.gif)

**How it sees and acts.** Each decision, the game state becomes 669 numbers from the agent's point
of view (seats rotated so it is always "player 0"). The network picks from 125 possible actions
(buy, build on square X, mortgage square Y, accept, reject...) with every illegal one masked out.
For trades, a candidate generator builds up to 16 sensible offers (set-completing swaps, cash
deals, counteroffers), and a small scorer inside the network picks one or "no trade".

**How it was trained.** Trading is the hardest thing to learn, so the agent learned it in stages,
each starting from the one before:

```mermaid
flowchart LR
    A["Fixed bots<br/>75M decisions<br/>16.4%"] --> B["Self-play league<br/>200M decisions<br/>21.8%"]
    B --> C["Answering offers<br/>300M decisions<br/>40.1%"]
    C --> D["Proposing its own trades<br/>300M decisions<br/>57.2%"]
```

*Win rates against 3 heuristic bots after each stage.* In the self-play league the other seats are
filled by the current policy, older snapshots of itself and a pool of bots, with Elo ratings to
track progress and a fixed benchmark as a guard rail, so the agent can't just get good at beating
itself.

![Win rate through the training stages](docs/rl/charts/stages_curve.png)

**Where the gain came from.** The same weights, played in different trade modes on the same games:
learned answers to offers are worth about +5 points, making proposals at all about +12, and
choosing its own proposals instead of the heuristic bot's another +17. Everything outside trading
(buying, building, jail, money) moved only +2.4 points.

![What each part of trading is worth](docs/rl/charts/trade_modes.png)

**What it learned.** Compared with the heuristic bot in the same seat:
* It completes colour sets early through lopsided trades (first full set in round 16, the bot in
  round 20) and builds at once, 84 to 86% of the time at every level. No "stop at 3 houses".
* It runs on less cash and mortgages about 10 times a game to build sooner.
* Its value head knows when it is winning (Brier score 0.130 against 0.251 for the obvious guess).

**What mattered (ablations).** 12 extra training runs, each idea tested with 2 random seeds against
a control on the same games:

| Idea | Effect | Verdict |
|---|---|---|
| Self-play league | Without it: better against heuristic bots, but **−3 to −5 points against learned players** and twice the proposal spam | **Essential** |
| Heuristic bot's offer as a starting hint | Slightly better without it | Not needed |
| Reading the heuristic bot's valuation of the partner | About level without it | Not needed |
| Reward shaping on net worth | +1.4 points | Small |
| Small cost for every refused proposal | Halves proposal spam for about 1.4 points | Worth it against paid LLM players |

![Ablation effects](docs/rl/charts/ablation_effects.png)

The full write-up, with every number, chart and limitation, is in
[`docs/rl/RESULTS.md`](docs/rl/RESULTS.md).

## What the LLMs do at the table

Some behaviours repeat across games:
* **Haiku accepts swaps that complete the other side's set too.** The bot offered Haarlem for
  Eindhoven plus 140 fl in two separate games, and Haiku accepted both times ("Haarlem completes
  my Cegła set"). By Monte Carlo, that deal cost it 42 and then 65 points of win probability.
* **Sonnet blocks, even when it hurts.** It refused every offer for Kielce, the street that
  completes Opus's set, 14 times in one game, even with almost no cash left, and went bankrupt
  first. Some of those offers would have helped it.
* **Opus haggles.** It makes most of the proposals, counters sensibly, and in the tournament game
  handled all 4 clearly good or bad offers it faced correctly.
* **Promises are rare:** 4 in 42 negotiations, all from Opus.
* **Against the RL agent,** Haiku countered 47% of its offers instead of refusing, and lost 3.2 to
  3.4 points of win probability per deal it made with it.

## Honest limitations

* The bots, the candidate offers and the fair-value judge all share the heuristic bot's valuation
  model, so the agent's bargaining is partly tuned to it. The Claude showcase is the first
  independent test, and it's only 63 games.
* The headline numbers come from one training seed per stage; one seed moves a run by about
  1 point.
* Where the answer is usually no, the agent proposes too often. A refusal costs nothing in the
  game, but against LLM players every proposal is a paid API call.

## Listen mode

The replay [Sonnet won't sell](https://zorzalabs.github.io/handel/?game=kielce) has voices: press
**Listen** for the one-minute version, or **Hear all 14 offers**. The board follows each line, and the
captions show what the models wrote, word for word. AI voices made with [elevenlabs.io](https://elevenlabs.io)
(free plan, non-commercial use only: the MIT licence of this repository does not cover the audio files).

* `scripts/make_voices.py` takes the lines from the replay and has ElevenLabs read each of them once. The mp3
  files and a list that ties each line to its replay frame are in `viewer/voices/`.
* `web/src/listen/` is the player. It only plays those files: the website never calls ElevenLabs and has no key.

To regenerate the audio, put `ELEVENLABS_API_KEY` in `.env` and choose the voices in `CANDIDATES` and
`CHOSEN` in the script (the two used here, George and Alice, are old default voices that ElevenLabs is
switching off in 2027). Then:

```bash
python3 scripts/make_voices.py script         # the lines and their character count, free
python3 scripts/make_voices.py voices --try   # which voices your account can use
python3 scripts/make_voices.py generate       # prints the cost first, stops above 6,000 characters in total
python3 scripts/make_voices.py check          # every line has its audio, free
(cd web && npm ci && npm run build:listen && npm run serve:viewer)   # listen to the result
```

Lines are cached by text, voice and model in `runs/voices/`, so nothing is paid for twice.

## Quick start

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups                 # everything, including torch for the RL agent
uv run pytest -m "not slow"          # fast tests (all of them: uv run pytest)

# watch recorded games in the browser
python3 -m http.server 8765 --directory viewer      # then open http://localhost:8765
(cd web && npm ci && npm run build:listen)          # optional: adds the Listen buttons

# the RL agent
uv run handel-play configs/rl_vs_bots.toml --seed 1               # play it against 3 heuristic bots
uv run handel-rl-eval models/handel_rl_final.pt --opponents heuristic,heuristic,heuristic --games 4000 --rotate --seed 0
uv run handel-tournament configs/tournament_rl_offline.toml       # 2,000 games, about 2 minutes
uv run handel-train configs/rl/league_4p_full.toml                # train the last stage (about 9 hours)

# bots and offline LLM stand-ins, no API key needed
uv run handel-sim --games 10000
uv run handel-tournament configs/tournament_offline.toml

# real LLM players (costs money; every tournament config has a euro budget)
cp .env.example .env                 # add your OpenRouter API key
uv run handel-play configs/claude_trio.toml --seed 1
uv run handel-value results/claude_trio/game_1.json   # fair value of every offer in that game
```

Any seat in a play or tournament config can be a bot, an LLM or an RL checkpoint:

```toml
[[seats]]
type = "rl"
checkpoint = "models/handel_rl_final.pt"
sample = false   # always the most likely action
```

## Repository layout

```
src/handel/
  engine/       board, cards, actions, game state and all rule logic
  bots/         random, always-buy and heuristic bots
  llm/          prompts, reply parsing, OpenRouter client, LLM agent, reply cache and spend ledger
  rl/           observation, action masks, policy network, PPO, league, trade candidates,
                evaluation and analysis tools, RL seats for tournaments
  runner.py     game loop and parallel simulation
  tournament.py seat rotation, resume, budget
  analysis.py   confidence intervals, head-to-head, trade quality
  fairvalue.py  Monte Carlo trade values
  export.py     game record to replay for the viewer
configs/        play and tournament configs; configs/rl/ for training
models/         trained RL checkpoints
viewer/         static replay viewer, recorded games and voices
notebooks/      analysis notebooks that rebuild the charts
docs/           RL results write-up, benchmark details, charts
tests/          470+ tests
```

## Build history

The project was built in 14 milestones, one per commit series:

| Phase | Milestone |
|---|---|
| 1 | Deterministic game engine, rule-based bots and tests |
| 2 | LLM agents over OpenRouter |
| 3 | Negotiation: counteroffers, messages and promises |
| 4 | Monte Carlo fair value of trades |
| 5 | Resumable tournaments with a reply cache and a euro budget |
| 6 | Analysis with confidence intervals and trade quality |
| 7 | Web replay viewer and demo GIF |
| 8 | RL foundations: observation encoder, masked action space, rollouts, evaluation |
| 9 | PPO from scratch, first training against fixed bots |
| 10 | Self-play league with snapshots, Elo ratings and guard rails |
| 11 | Learning to answer trade offers |
| 12 | Learning to propose trades: candidate generator and scorer |
| 13 | Ablations, strategy analysis and value calibration |
| 14 | RL agent in tournaments and the viewer; showcase against Claude Haiku |

More detail on the engine, the LLM agents, fair value, tournaments and the viewer is in
[`docs/BENCHMARK.md`](docs/BENCHMARK.md); the training configs are explained in
[`configs/rl/README.md`](configs/rl/README.md).
