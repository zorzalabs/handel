"""Reference games with LLM seats, for checking the browser version of the LLM player.

The play page can seat language models (through OpenRouter, with the player's
own key). Its TypeScript port of :class:`~handel.llm.agent.LLMAgent` must send
exactly the prompts this package sends and turn replies into exactly the same
moves. This module plays games offline, with no API calls: the LLM seats are
answered by :class:`TraderClient`, a fake model that reads the prompt and
replies like a sloppy trader (buys, builds, proposes and counters trades,
writes messages and promises, and now and then sends a malformed or illegal
reply). Every call is recorded: the messages sent and the reply received.

The TypeScript check (``web/parity/llm-parity.mjs``) replays each game with its
own LLM agent fed the recorded replies, and requires the same messages on every
call and the same game, event by event.

    uv run python -m handel.llm.web_export out/llm-games.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ..bots import make_bot
from ..engine.state import GameConfig
from ..runner import bot_seed, play_game
from .agent import LLMAgent
from .client import Completion, message_text

# Lineups: "llm" is a fake LLM seat. Several table sizes, both manage policies, short and full games.
LINEUPS: list[dict[str, Any]] = [
    {"lineup": ["llm", "heuristic", "llm", "heuristic"], "max_rounds": 60, "manage_policy": "opportunity"},
    {"lineup": ["heuristic", "llm"], "max_rounds": 150, "manage_policy": "opportunity"},
    {"lineup": ["llm", "llm", "heuristic_notrade"], "max_rounds": 40, "manage_policy": "always"},
    {"lineup": ["random", "llm", "heuristic", "always_buy", "llm"], "max_rounds": 50, "manage_policy": "opportunity"},
]
ERROR_RATES = (0.0, 0.25)  # alternating by seat: a careful and a sloppy fake model

_DECISION = re.compile(r"^DECISION: (\w+)$", re.MULTILINE)
_OPTIONS = re.compile(r"^OPTIONS: (.*)$", re.MULTILINE)
_ME = re.compile(r"You are P(\d+)\.")
_OWNED = re.compile(r"([^|:\n]+?) \(#(\d+)\): P(\d+)(, [^|\n]*)?")
_PLAYERS = re.compile(r"^- P(\d+)(?: \(you\))?: cash", re.MULTILINE)


class TraderClient:
    """A fake model for reference games: plausible, varied, sometimes wrong, and seeded."""

    def __init__(self, seed: int, error_rate: float = 0.0) -> None:
        self.rng = random.Random(seed)
        self.error_rate = error_rate
        self.calls: list[dict] = []
        self.system: str | None = None

    def complete(self, model: str, messages: list[dict], **params: Any) -> Completion:
        system = message_text(messages[0])
        if self.system is None:
            self.system = system
        elif system != self.system:
            raise AssertionError("the system prompt changed during a game")
        prompt = message_text(next(m for m in messages if m["role"] == "user"))
        text = self._reply(prompt)
        self.calls.append({"messages": [{"role": m["role"], "content": message_text(m)} for m in messages[1:]],
                           "reply": text})
        return Completion(text, len(prompt) // 4, len(text) // 4, model=model)

    # --- replies ----------------------------------------------------------------------------

    def _reply(self, prompt: str) -> str:
        rng = self.rng
        if rng.random() < self.error_rate:
            return rng.choice([
                "I think I'll buy it!",
                '{"action": "teleport"}',
                '{"actions": [{"type": "build", "property": "Atlantis"}], "trade": null}',
                '{"actions": "build everything"}',
                '{"action": "accept", "trade": {"to": "P9"}}',
                '```json\n{"actions": [{"type": "mortgage", "property": 0}]}\n```',
                "",
            ])
        kind = (_DECISION.search(prompt) or [None, ""])[1]
        opts = json.loads((_OPTIONS.search(prompt) or [None, "[]"])[1])
        me = int((_ME.search(prompt) or [None, "0"])[1])
        owned = self._owned(prompt)
        if kind == "manage":
            obj = self._manage(prompt, opts, me, owned)
        elif kind == "raise_funds":
            k = len(opts) if rng.random() < 0.8 else rng.randrange(len(opts) + 1)
            obj = {"actions": [self._ref(o) for o in opts[:k]], "reasoning": "Raise what I owe."}
        elif kind == "respond":
            obj = self._respond(opts, me, owned)
        else:
            obj = {**rng.choice(opts)} if opts else {}
            if obj and rng.random() < 0.3:
                obj["action"] = obj["action"].upper() if rng.random() < 0.5 else obj["action"].replace("_", " ")
            obj["reasoning"] = rng.choice(["Seems fine.", "Cash matters more.", "Ł and ź are fine: „ok”."])
        return self._wrap(obj)

    def _wrap(self, obj: dict) -> str:
        text = json.dumps(obj, ensure_ascii=self.rng.random() < 0.5)
        r = self.rng.random()
        if r < 0.15:
            return f"```json\n{text}\n```"
        if r < 0.25:
            return f"Here is my move: {text} Good luck!"
        return text

    @staticmethod
    def _owned(prompt: str) -> dict[int, list[tuple[str, int, bool]]]:
        """Owner -> [(name, #, has buildings or mortgage)], from the PROPERTIES BY GROUP section."""
        section = prompt.split("PROPERTIES BY GROUP", 1)[-1].split("\n\n", 1)[0]
        out: dict[int, list[tuple[str, int, bool]]] = {}
        for m in _OWNED.finditer(section):
            name = m.group(1).strip().lstrip("-").split(":")[-1].strip()
            busy = bool(m.group(4)) and ("house" in m.group(4) or "hotel" in m.group(4) or "mortgaged" in m.group(4))
            out.setdefault(int(m.group(3)), []).append((name, int(m.group(2)), busy))
        return out

    def _ref(self, opt: dict) -> dict:
        """The option with its property named in one of the forms the parser accepts."""
        name = opt["property"]
        r = self.rng.random()
        if r < 0.2:
            ref: Any = name.lower()
        elif r < 0.3:
            ref = name.replace("ł", "l").replace("ó", "o").replace("ą", "a").replace("ę", "e")
        else:
            ref = name
        return {**opt, "property": ref}

    def _prop(self, name: str, pos: int) -> Any:
        r = self.rng.random()
        return pos if r < 0.15 else f"#{pos}" if r < 0.3 else f"{name} (#{pos})" if r < 0.4 else name

    def _manage(self, prompt: str, opts: list, me: int, owned: dict) -> dict:
        rng = self.rng
        k = min(len(opts), int(rng.random() * 3))
        obj: dict[str, Any] = {"actions": [self._ref(o) for o in rng.sample(opts, k)], "trade": None}
        others = [p for p in owned if p != me and owned[p]]
        if "You may also propose ONE trade" in prompt:
            if others and rng.random() < 0.45:
                obj["trade"] = self._offer(me, rng.choice(others), owned, to=True)
        elif rng.random() < 0.1:  # a trade although none may be proposed: an invalid reply
            obj["trade"] = {"to": "P0", "give": {"cash": 10}}
        obj["reasoning"] = rng.choice(["Build where it pays.", "Try to complete a set.", "Nothing worth doing."])
        return obj

    def _offer(self, me: int, other: int, owned: dict, to: bool) -> dict:
        rng = self.rng
        mine = [x for x in owned.get(me, []) if not x[2] or rng.random() < 0.2]
        theirs = [x for x in owned.get(other, []) if not x[2] or rng.random() < 0.2]
        give = {"properties": [self._prop(n, q) for n, q, _ in rng.sample(mine, min(len(mine), rng.choice([0, 0, 1, 2])))],
                "cash": rng.choice([0, 0, 50, 120, 300])}
        recv = {"properties": [self._prop(n, q) for n, q, _ in rng.sample(theirs, min(len(theirs), rng.choice([1, 1, 2])))],
                "cash": rng.choice([0, 0, 0, 40])}
        if rng.random() < 0.3:
            give.pop("cash")
        offer: dict[str, Any] = {"give": give, "receive": recv}
        if to:
            offer["to"] = rng.choice([f"P{other}", f"p{other}", other, f"player {other}"])
        if rng.random() < 0.7:
            offer["message"] = rng.choice(["Fair deal for both of us.", "You need cash; I need this set.",
                                           "Take it or leave it — ostatnia oferta.", ""])
        if rng.random() < 0.4:
            offer["promises"] = rng.choice([["I will not build on it for 5 rounds"], "No rent wars.",
                                            ["one", "two", "three", "four"]])
        return offer

    def _respond(self, opts: list, me: int, owned: dict) -> dict:
        rng = self.rng
        choices = [o["action"] for o in opts]
        a = rng.choice(choices)
        obj: dict[str, Any] = {"action": a}
        if rng.random() < 0.6:
            obj["message"] = rng.choice(["Deal.", "No thanks.", "Too little for my set.", ""])
        if a == "counter":
            other = next((p for p in owned if p != me), None)
            obj["counter"] = self._offer(me, other if other is not None else me, owned, to=False)
        elif rng.random() < 0.05:
            obj["action"] = "counter"  # possibly not allowed: exercises the error path
        obj["reasoning"] = rng.choice(["Worth it.", "Not enough.", "Let's haggle."])
        return obj


def record_games(seeds: int = 3) -> dict:
    """Every lineup in ``LINEUPS`` on seeds 0..seeds-1, with every LLM call recorded."""
    games = []
    t0 = time.perf_counter()
    for spec in LINEUPS:
        config = replace(GameConfig(), max_rounds=spec["max_rounds"])
        for seed in range(seeds):
            agents: list[Any] = []
            clients: dict[int, TraderClient] = {}
            for i, name in enumerate(spec["lineup"]):
                if name == "llm":
                    clients[i] = TraderClient(bot_seed(seed, i), ERROR_RATES[len(clients) % 2])
                    agents.append(LLMAgent(clients[i], "fake/trader", name=f"llm{i}",
                                           manage_policy=spec["manage_policy"], history_events=12))
                else:
                    agents.append(make_bot(name, bot_seed(seed, i)))
            result, state = play_game(agents, seed=seed, config=config, record=True)
            d = asdict(result)
            d.pop("agent_stats", None)
            games.append({
                **spec, "seed": seed, "result": d, "log": state.log,
                "seats": {str(i): {"system": c.system, "calls": c.calls,
                                   "fallbacks": agents[i].stats.fallbacks,
                                   "first_try_invalid": agents[i].stats.first_try_invalid}
                          for i, c in clients.items()},
            })
    return {"games": games, "python_seconds": time.perf_counter() - t0}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Reference games with LLM seats for the browser version.")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=3, help="games per lineup")
    args = ap.parse_args(argv)
    doc = record_games(args.seeds)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(doc, fh)
    calls = sum(len(s["calls"]) for g in doc["games"] for s in g["seats"].values())
    retries = sum(s["first_try_invalid"] for g in doc["games"] for s in g["seats"].values())
    trades = sum(g["result"]["trades_proposed"] for g in doc["games"])
    print(f"wrote {out}: {len(doc['games'])} games, {calls:,} LLM calls ({retries} first replies invalid), "
          f"{trades} trades proposed, {doc['python_seconds']:.1f} s")


if __name__ == "__main__":
    main()
