"""Exercise the Pages build against the checked-in and synthetic showcases."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_pages", ROOT / "scripts" / "build_pages.py")
assert SPEC is not None and SPEC.loader is not None
build_pages = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_pages)


def test_build_copies_the_real_showcase(tmp_path):
    out = tmp_path / "site"
    showcase = json.loads((ROOT / "viewer/replays/showcase.json").read_text(encoding="utf-8"))
    assert build_pages.build(out) == showcase
    for name in ("index.html", "app.js", "style.css", "social-preview.png", ".nojekyll"):
        assert (out / name).is_file()
    for game in showcase:
        filename = game["file"]
        assert (out / "replays" / filename).read_bytes() == (ROOT / "viewer/replays" / filename).read_bytes()
    index = json.loads((out / "replays/index.json").read_text(encoding="utf-8"))
    assert index == [{"file": game["file"], "title": game["title"]} for game in showcase]


@pytest.fixture
def fake_viewer(tmp_path, monkeypatch):
    viewer = tmp_path / "viewer"
    replays = viewer / "replays"
    replays.mkdir(parents=True)
    for name in ("index.html", "app.js", "style.css"):
        (viewer / name).touch()
    replay = {
        "format": "handel-replay/1",
        "frames": [{"round": 0}],
        "negotiations": [{"round": 0, "steps": [{"message": "A fair offer"}], "reply": None}],
    }
    (replays / "tiny.json").write_text(json.dumps(replay), encoding="utf-8")
    monkeypatch.setattr(build_pages, "VIEWER", viewer)
    return replays / "showcase.json"


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing_key", "has no blurb"),
        ("duplicate_slug", "duplicate slug tiny"),
        ("missing_round", "moment round 2 is not in the replay"),
        ("missing_message", "no message in round 1 contains"),
    ],
)
def test_build_rejects_invalid_showcase(fake_viewer, tmp_path, case, message):
    game = {"slug": "tiny", "file": "tiny.json", "title": "Tiny", "blurb": "A synthetic replay"}
    showcase = [game]
    if case == "missing_key":
        del game["blurb"]
    elif case == "duplicate_slug":
        showcase.append(dict(game))
    elif case == "missing_round":
        game["moments"] = [{"round": 2}]
    else:
        game["moments"] = [{"round": 1, "find": "missing words"}]
    fake_viewer.write_text(json.dumps(showcase), encoding="utf-8")
    with pytest.raises(SystemExit, match=message):
        build_pages.build(tmp_path / "site")
