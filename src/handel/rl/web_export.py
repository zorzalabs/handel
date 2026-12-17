"""What the browser version of Handel needs from Python: the policy weights and reference data.

The browser runs the engine, the bots and the RL agent in TypeScript (``web/``).
They must behave exactly like the Python code, so this module writes:

* ``weights``: the policy network as a small binary file that the TypeScript
  forward pass reads (``web/public/models/handel_rl_final.bin``, committed;
  a test checks it still matches the checkpoint). Layout, all little-endian::

      bytes 0..3      b"HNDL"
      bytes 4..7      uint32: length H of the JSON header
      H bytes         the header (UTF-8): {"format", "policy", "trade_mode", "checkpoint", "tensors"}
      zero padding    to a multiple of 4 bytes
      float32 data    every tensor of "tensors" in that order, row-major, no gaps

  ``tensors`` lists ``{"name", "shape"}`` with the names of the PyTorch state dict.

* ``states``: decision states from games of the RL agent against heuristic
  bots, with the action and log probabilities ``NumpyPolicy`` gives, for
  checking the TypeScript forward pass (gzipped JSON, ``write_states``).

* ``games``: whole games with their event logs and results (bot lineups, and
  the RL agent in every seat), for checking the TypeScript engine, bots and
  agent event by event.

    uv run python -m handel.rl.web_export weights models/handel_rl_final.pt web/public/models/handel_rl_final.bin
    uv run python -m handel.rl.web_export states models/handel_rl_final.pt out/states.json.gz
    uv run python -m handel.rl.web_export games models/handel_rl_final.pt out/games.json.gz
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import random
import struct
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..bots import make_bot
from ..engine.board import BOARD
from ..fairvalue import rollout_winner
from ..runner import bot_seed, play_game
from .actions import NUM_ACTIONS, NUM_PROPOSE_SLOTS
from .agent import RLAgent
from .policy import NumpyPolicy, PolicyNet, load_checkpoint, pad_candidates
from .seat import make_rl_seat
from .trade import DEFAULT_TRADE_MODE

MAGIC = b"HNDL"
WEIGHTS_FORMAT = 1

# --- weights -------------------------------------------------------------------------------


def weights_bytes(net: PolicyNet, trade_mode: str, checkpoint: str) -> bytes:
    """The policy as the binary file described in the module docstring (same input, same bytes)."""
    tensors = [(k, v.detach().cpu().numpy().astype("<f4")) for k, v in net.state_dict().items()]
    header = {"format": WEIGHTS_FORMAT, "policy": asdict(net.cfg), "trade_mode": trade_mode,
              "checkpoint": checkpoint, "tensors": [{"name": k, "shape": list(a.shape)} for k, a in tensors]}
    head = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out = bytearray(MAGIC + struct.pack("<I", len(head)) + head)
    out += b"\0" * (-len(out) % 4)
    for _, a in tensors:
        out += np.ascontiguousarray(a).tobytes()
    return bytes(out)


def read_weights(data: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """(header, tensors) of a weights file: the reader the TypeScript side mirrors."""
    if data[:4] != MAGIC:
        raise ValueError("not a Handel weights file")
    (h,) = struct.unpack("<I", data[4:8])
    header = json.loads(data[8:8 + h].decode("utf-8"))
    if header.get("format") != WEIGHTS_FORMAT:
        raise ValueError(f"unknown weights format {header.get('format')!r}")
    offset = 8 + h + (-(8 + h) % 4)
    tensors = {}
    for t in header["tensors"]:
        size = int(np.prod(t["shape"]))
        tensors[t["name"]] = np.frombuffer(data, dtype="<f4", count=size, offset=offset).reshape(t["shape"])
        offset += 4 * size
    if offset != len(data):
        raise ValueError(f"weights file has {len(data) - offset} bytes after the last tensor")
    return header, tensors


def write_weights(checkpoint: str | Path, out: str | Path) -> Path:
    net, meta = load_checkpoint(checkpoint)
    mode = meta.get("trade_mode") or DEFAULT_TRADE_MODE
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(weights_bytes(net, mode, Path(checkpoint).name))
    return path


# --- decision states -----------------------------------------------------------------------


def record_states(policy: NumpyPolicy, trade_mode: str, count: int, seed: int = 0,
                  candidate_share: float = 0.4) -> list[dict]:
    """``count`` decision states from deterministic games against three heuristic bots.

    The RL seat rotates through the four seats. About ``candidate_share`` of the
    states have trade candidates (when the games have that many), so the
    candidate scorer is checked as well as the plain policy head.
    """
    plain: list[dict] = []
    with_cands: list[dict] = []
    game = 0
    want_c = round(count * candidate_share)
    while (len(plain) < count - want_c or len(with_cands) < want_c) and game < 400:
        gseed = seed + game
        rl_seat = game % 4
        agent = RLAgent(policy, seed=gseed, deterministic=True, trade_mode=trade_mode, record=True)
        agents = [agent if i == rl_seat else make_bot("heuristic", bot_seed(gseed, i)) for i in range(4)]
        play_game(agents, seed=gseed)
        for k, st in enumerate(agent.steps):
            row = {"game": gseed, "seat": rl_seat, "step": k, "phase": st.phase, "obs": st.obs, "mask": st.mask,
                   "cands": st.cands, "numpy_action": st.action}
            (with_cands if st.cands is not None and len(st.cands) else plain).append(row)
        game += 1
    rng = random.Random(seed)
    n_c = min(len(with_cands), want_c)
    picked = rng.sample(with_cands, n_c) + rng.sample(plain, min(len(plain), count - n_c))
    picked.sort(key=lambda r: (r["game"], r["step"]))
    return picked


def torch_actions(net: PolicyNet, states: list[dict]) -> list[int]:
    return [net.act(st["obs"], st["mask"], deterministic=True, cands=st["cands"])[0] for st in states]


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def numpy_logp(policy: NumpyPolicy, st: dict) -> np.ndarray:
    """``NumpyPolicy``'s log probabilities as a full row (illegal actions -1e9)."""
    legal, logp, _ = policy.distribution(st["obs"], st["mask"], st["cands"])
    row = np.full(NUM_ACTIONS, -1e9, dtype=np.float32)
    row[legal] = logp
    return row


def write_states(states: list[dict], torch_picks: list[int], path: str | Path, cand_features: int,
                 policy: NumpyPolicy) -> Path:
    """Gzipped JSON: shapes, then each input as one base64 block of little-endian values."""
    n = len(states)
    obs = np.stack([s["obs"] for s in states]).astype("<f4")
    mask = np.stack([s["mask"] for s in states]).astype(np.uint8)
    f = max(cand_features, 1)
    cands = np.zeros((n, NUM_PROPOSE_SLOTS, f), dtype="<f4")
    n_cands = []
    for i, s in enumerate(states):
        c = s["cands"]
        n_cands.append(0 if c is None else len(c))
        if c is not None and len(c):
            cands[i] = pad_candidates(c)
    logp = np.stack([numpy_logp(policy, s) for s in states]).astype("<f4")
    doc = {"count": n, "obs_size": int(obs.shape[1]), "num_actions": NUM_ACTIONS, "slots": NUM_PROPOSE_SLOTS,
           "cand_features": f, "obs": _b64(obs), "mask": _b64(mask), "cands": _b64(cands), "n_cands": n_cands,
           "numpy_logp": _b64(logp),
           "phase": [s["phase"] for s in states], "game": [s["game"] for s in states],
           "numpy_action": [int(s["numpy_action"]) for s in states], "torch_action": [int(a) for a in torch_picks]}
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return out


# --- whole games ---------------------------------------------------------------------------

# Python's random module on awkward seeds (the TypeScript port of MT19937 must give the same numbers).
RANDOM_SEEDS = [0, 1, 7, 42, 2**31 - 1, 2**32, 2**32 + 5, bot_seed(123456, 3), 10**30, -17]
# Bot lineups (several sizes and mixes) and lineups with the RL agent ("rl") in every seat.
BOT_LINEUPS = [["random", "always_buy", "random", "always_buy"], ["always_buy", "always_buy"],
               ["random"] * 6, ["always_buy", "random", "always_buy"], ["random", "random"],
               ["heuristic"] * 4, ["heuristic", "heuristic_notrade", "always_buy", "random"],
               ["heuristic_notrade", "heuristic", "heuristic"]]
RL_LINEUPS = [["rl", "heuristic", "heuristic", "heuristic"], ["heuristic", "rl", "heuristic", "heuristic"],
              ["heuristic", "heuristic", "rl", "heuristic"], ["heuristic", "heuristic", "heuristic", "rl"],
              ["rl", "heuristic_notrade", "always_buy", "random"], ["heuristic", "rl"],
              ["random", "heuristic", "rl"]]


# Monte Carlo win probabilities (what the play page's chart shows): in the first game of the first
# ROLLOUT_GAMES lineups with the RL agent, the winners of ROLLOUT_SEEDS rollouts every ROLLOUT_EVERY rounds.
ROLLOUT_GAMES = 3
ROLLOUT_EVERY = 20
ROLLOUT_SEEDS = 16


def random_sequences() -> list[dict]:
    out = []
    for seed in RANDOM_SEEDS:
        r = random.Random(seed)
        floats = [r.random() for _ in range(50)]
        bits = [r.getrandbits(k) for k in (1, 3, 8, 16, 31, 32, 0, 5)]
        below = [r._randbelow(n) for n in (1, 2, 3, 6, 7, 16, 100, 1000)]
        shuffled = list(range(20))
        r.shuffle(shuffled)
        out.append({"seed": str(seed), "random": floats, "getrandbits": bits, "randbelow": below,
                    "shuffle": shuffled, "after": r.random()})
    return out


def record_games(checkpoint: str | Path, bot_games: int = 25, rl_games: int = 10, first_seed: int = 0) -> dict:
    """Reference games: every bot lineup ``bot_games`` times, every RL lineup ``rl_games`` times.

    The RL seat is ``make_rl_seat`` (what tournaments and ``handel-play`` use)
    with the most likely action at every decision. Each game keeps its event
    log and its result. Some RL games also keep ``rollouts``: the winners of
    ``ROLLOUT_SEEDS`` rollouts (seeds 0, 1, ...) at the start of every
    ``ROLLOUT_EVERY``-th round.
    """
    games = []
    t0 = time.perf_counter()
    for lineups, count in ((BOT_LINEUPS, bot_games), (RL_LINEUPS, rl_games)):
        for li, lineup in enumerate(lineups):
            for seed in range(first_seed, first_seed + count):
                agents = [make_rl_seat(str(checkpoint), bot_seed(seed, i), explain=False) if name == "rl"
                          else make_bot(name, bot_seed(seed, i)) for i, name in enumerate(lineup)]
                checks: list[dict] = []

                def on_round(s, checks=checks):  # noqa: ANN001, ANN202
                    if s.round % ROLLOUT_EVERY == 0:
                        checks.append({"round": s.round, "turn": s.turn,
                                       "winners": [rollout_winner(s, i) for i in range(ROLLOUT_SEEDS)]})

                with_rollouts = lineups is RL_LINEUPS and li < ROLLOUT_GAMES and seed == first_seed
                result, state = play_game(agents, seed=seed, record=True, on_round=on_round if with_rollouts else None)
                d = asdict(result)
                d.pop("agent_stats", None)
                game = {"lineup": lineup, "seed": seed, "result": d, "log": state.log}
                if checks:
                    game["rollouts"] = checks
                games.append(game)
    return {"random": random_sequences(),
            "board": [{"index": s.index, "name": s.name, "kind": int(s.kind), "group": s.group, "price": s.price,
                       "rents": list(s.rents), "house_cost": s.house_cost, "tax": s.tax} for s in BOARD],
            "checkpoint": Path(checkpoint).name, "games": games, "python_seconds": time.perf_counter() - t0}


def write_json_gz(doc: dict, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Weights and reference data for the browser version.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weights", help="write the policy weights file")
    w.add_argument("checkpoint")
    w.add_argument("out")
    s = sub.add_parser("states", help="record decision states with the numpy policy's choices")
    s.add_argument("checkpoint")
    s.add_argument("out")
    s.add_argument("--count", type=int, default=1000)
    s.add_argument("--seed", type=int, default=0, help="first game seed")
    g = sub.add_parser("games", help="record reference games with event logs")
    g.add_argument("checkpoint")
    g.add_argument("out")
    g.add_argument("--bot-games", type=int, default=25, help="games per bot lineup")
    g.add_argument("--rl-games", type=int, default=10, help="games per lineup with the RL agent")
    args = ap.parse_args(argv)

    if args.cmd == "weights":
        path = write_weights(args.checkpoint, args.out)
        print(f"wrote {path} ({path.stat().st_size:,} bytes)")
    elif args.cmd == "states":
        net, meta = load_checkpoint(args.checkpoint)
        policy = NumpyPolicy.from_net(net)
        states = record_states(policy, meta.get("trade_mode") or DEFAULT_TRADE_MODE, args.count, args.seed)
        picks = torch_actions(net, states)
        same = sum(int(a == s["numpy_action"]) for a, s in zip(picks, states))
        with_c = sum(1 for s in states if s["cands"] is not None and len(s["cands"]))
        out = write_states(states, picks, args.out, net.cfg.cand_features, policy)
        print(f"wrote {out}: {len(states)} states ({with_c} with trade candidates), "
              f"torch agrees with numpy on {same}/{len(states)}")
    else:
        doc = record_games(args.checkpoint, args.bot_games, args.rl_games)
        out = write_json_gz(doc, args.out)
        rl = sum(1 for gm in doc["games"] if "rl" in gm["lineup"])
        events = sum(len(gm["log"]) for gm in doc["games"])
        print(f"wrote {out}: {len(doc['games'])} games ({rl} with the RL agent), {events:,} events, "
              f"{doc['python_seconds']:.1f} s")


if __name__ == "__main__":
    main()
