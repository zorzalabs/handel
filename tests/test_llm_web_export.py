"""Reference games with LLM seats for the browser version (handel.llm.web_export)."""

from dataclasses import replace

from handel.bots import make_bot
from handel.engine.state import GameConfig
from handel.llm import LLMAgent, ScriptedClient
from handel.llm.web_export import LINEUPS, record_games
from handel.runner import bot_seed, play_game


def test_recorded_replies_replay_each_game_exactly():
    doc = record_games(seeds=1)
    assert len(doc["games"]) == len(LINEUPS)
    kinds = set()
    for g in doc["games"]:
        agents = []
        scripted = {}
        for i, name in enumerate(g["lineup"]):
            if name == "llm":
                calls = g["seats"][str(i)]["calls"]
                scripted[i] = ScriptedClient([c["reply"] for c in calls])
                agents.append(LLMAgent(scripted[i], "fake/trader", name=f"llm{i}",
                                       manage_policy=g["manage_policy"], history_events=12))
            else:
                agents.append(make_bot(name, bot_seed(g["seed"], i)))
        _, state = play_game(agents, seed=g["seed"], config=replace(GameConfig(), max_rounds=g["max_rounds"]),
                             record=True)
        assert state.log == g["log"]
        for i, client in scripted.items():
            calls = g["seats"][str(i)]["calls"]
            assert len(client.calls) == len(calls)
            for sent, rec in zip(client.calls, calls):
                assert [m["content"] for m in sent[1:]] == [m["content"] for m in rec["messages"]]
                assert sent[0]["content"] == g["seats"][str(i)]["system"]
            kinds |= {c["messages"][0]["content"].split("DECISION: ")[1].split("\n")[0] for c in calls}
    assert {"buy", "manage", "respond"} <= kinds
    assert sum(g["result"]["trades_proposed"] for g in doc["games"]) > 0
