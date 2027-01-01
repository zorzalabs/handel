"""scripts/make_voices.py: the script taken from the replay, the audio list and the spending limit.
Nothing here calls ElevenLabs."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_voices", ROOT / "scripts" / "make_voices.py")
mv = importlib.util.module_from_spec(spec)
sys.modules["make_voices"] = mv  # dataclasses look their module up here
spec.loader.exec_module(mv)


@pytest.fixture(scope="module")
def replay():
    return mv.load_replay()


@pytest.fixture(scope="module")
def lines(replay):
    return mv.extract_script(replay)


@pytest.fixture
def audio_list():
    return json.loads(mv.AUDIO_LIST.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("a test tried to call ElevenLabs")
    monkeypatch.setattr(mv.urllib.request, "urlopen", refuse)


# --- the script


def test_script_is_fourteen_offers_each_refused(lines):
    assert len(lines) == 28
    assert [x.speaker for x in lines] == ["opus", "sonnet"] * 14
    assert [x.kind for x in lines] == ["propose", "reject"] * 14
    assert all(a.round == b.round for a, b in zip(lines[::2], lines[1::2]))


def test_script_is_in_order_and_word_for_word(replay, lines):
    frames = [x.frame for x in lines]
    assert frames == sorted(set(frames))
    said = {x["frame"]: x["message"] for n in replay["negotiations"]
            for x in [*n["steps"], *([n["reply"]] if n["reply"] else [])]}
    for x in lines:
        assert x.text == said[x.frame]
        assert replay["frames"][x.frame]["round"] + 1 == x.round


def test_script_leaves_out_other_deals_and_other_players(lines):
    # Opus also haggles with Haiku, and later asks the heuristic bot for Kielce (rounds 38 and 40).
    assert not {10, 15, 16, 22, 31, 38, 40} & {x.round for x in lines}


def test_promises_are_kept_apart_from_what_is_said(lines):
    promised = [x for x in lines if x.promises]
    assert [x.round for x in promised] == [28, 29]
    for x in promised:
        assert x.promises == ("I will not build on Polder for 3 rounds",)
        assert "build on Polder" not in x.spoken


def test_spoken_text_spells_out_money_and_players():
    players = [{"name": "opus-5.5"}, {"name": "sonnet-5.5"}, {"name": "haiku-5.5"}, {"name": "heuristic"}]
    assert mv.spoken_text("250 fl for a 110 fl street.", players) == "250 florins for a 110 florin street."
    assert mv.spoken_text("P0 needs Toruń from P2", players) == "Opus needs Toruń from Haiku"
    assert mv.spoken_text("2 of 3 Tulp, flat", players) == "2 of 3 Tulp, flat"


def test_ending_matches_the_replay(replay):
    end = mv.extract_ending(replay)
    assert end == {"frame": 272, "round": 34, "text": "Sonnet goes bankrupt in round 34. Haiku wins the game."}
    assert any(e["k"] == "bankrupt" and e["p"] == 1 for e in replay["frames"][272]["events"])


# --- the audio list


def test_every_line_has_audio(lines, audio_list):
    assert mv.problems(lines, audio_list) == []
    assert audio_list["ending"] == mv.extract_ending(mv.load_replay())
    assert audio_list["replay"] == mv.REPLAY.name and audio_list["attribution"] == "elevenlabs.io"


def test_short_version_rounds_exist(audio_list):
    rounds = {r["round"] for r in audio_list["lines"]}
    assert audio_list["short_rounds"] == [3, 24, 29, 30] and set(audio_list["short_rounds"]) <= rounds


def test_repeated_lines_share_a_file_and_others_do_not(audio_list):
    by_file: dict[str, set] = {}
    for r in audio_list["lines"]:
        by_file.setdefault(r["audio"], set()).add((r["speaker"], r["spoken"]))
    assert len(by_file) == 25 and all(len(said) == 1 for said in by_file.values())


def test_check_notices_what_is_broken(lines, audio_list, tmp_path):
    moved = copy.deepcopy(audio_list)
    moved["lines"][4]["frame"] += 1
    assert mv.problems(lines, moved) == ["05-opus: differs from the replay"]
    swapped = copy.deepcopy(audio_list)
    swapped["lines"][0], swapped["lines"][1] = swapped["lines"][1], swapped["lines"][0]
    assert "same order" in mv.problems(lines, swapped)[0]
    shorter = copy.deepcopy(audio_list)
    del shorter["lines"][3]
    assert "04-sonnet: not in the audio list" in mv.problems(lines, shorter)
    shutil.copytree(mv.OUT / "kielce", tmp_path / "kielce")
    (tmp_path / "kielce" / "09-opus.mp3").unlink()
    (tmp_path / "kielce" / "extra.mp3").write_bytes(b"x")
    assert mv.problems(lines, audio_list, tmp_path) == [
        "09-opus: kielce/09-opus.mp3 is missing or empty", "extra.mp3: no line uses it"]


# --- spending


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A fake ElevenLabs: counts the calls and answers with some bytes."""
    calls = []
    monkeypatch.setattr(mv, "WORK", tmp_path)
    monkeypatch.setattr(mv, "Ledger", lambda: real(tmp_path / "ledger.json"))
    monkeypatch.setattr(mv, "read_key", lambda: "test-key")
    monkeypatch.setattr(mv, "call", lambda key, path, body=None: calls.append(body["text"]) or b"mp3")
    return calls


real = mv.Ledger


def test_nothing_is_generated_twice(workspace, capsys):
    mv.generate([("a", "Hello", "v1"), ("b", "Hello", "v1"), ("c", "Hello", "v2")])
    assert workspace == ["Hello", "Hello"]  # once per voice
    assert "10 characters" in capsys.readouterr().out
    mv.generate([("a", "Hello", "v1"), ("c", "Hello", "v2")])
    assert len(workspace) == 2 and "Nothing to generate" in capsys.readouterr().out


def test_cache_key_depends_on_text_voice_and_model():
    keys = {mv.cache_key("a", "v", "m"), mv.cache_key("b", "v", "m"), mv.cache_key("a", "w", "m"), mv.cache_key("a", "v", "n")}
    assert len(keys) == 4


def test_limit_covers_all_runs_together(workspace):
    mv.generate([("a", "x" * 4000, "v")])
    with pytest.raises(SystemExit, match="over the limit"):
        mv.generate([("b", "y" * 2001, "v")])
    assert len(workspace) == 1  # stopped before the call
    mv.generate([("c", "z" * 2000, "v")])
    assert len(workspace) == 2 and mv.Ledger().chars == 6000


def test_an_error_never_shows_the_key(monkeypatch):
    def fail(*_a, **_k):
        raise mv.urllib.error.HTTPError("u", 401, "no", {}, __import__("io").BytesIO(b"bad key sk_secret"))
    monkeypatch.setattr(mv.urllib.request, "urlopen", fail)
    with pytest.raises(mv.ApiError) as e:
        mv.call("sk_secret", "/v1/models")
    assert "sk_secret" not in str(e.value) and "401" in str(e.value)
