"""The browser version's weights file and reference data (``handel.rl.web_export``).

The TypeScript side is checked against this data in CI (``web/parity``); these
tests make sure the data itself is right.
"""

import gzip
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")  # RL tests need the "rl" dependency group; skip without it
pytest.importorskip("torch")

from handel.rl.policy import NumpyPolicy, PolicyConfig, load_checkpoint  # noqa: E402
from handel.rl.web_export import (  # noqa: E402
    read_weights,
    record_games,
    record_states,
    weights_bytes,
    write_json_gz,
    write_weights,
)

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "handel_rl_final.pt"
SHIPPED = ROOT / "web" / "public" / "models" / "handel_rl_final.bin"


def test_the_shipped_weights_file_matches_the_checkpoint(tmp_path):
    """The committed file is exactly what the exporter writes from the checkpoint today."""
    fresh = write_weights(CHECKPOINT, tmp_path / "w.bin")
    assert SHIPPED.read_bytes() == fresh.read_bytes(), (
        "web/public/models/handel_rl_final.bin is out of date: run "
        "`uv run python -m handel.rl.web_export weights models/handel_rl_final.pt web/public/models/handel_rl_final.bin`")


def test_the_weights_file_holds_the_exact_network():
    net, meta = load_checkpoint(CHECKPOINT)
    header, tensors = read_weights(SHIPPED.read_bytes())
    assert header["trade_mode"] == meta["trade_mode"] == "full"
    assert header["checkpoint"] == CHECKPOINT.name
    assert PolicyConfig(**header["policy"]) == net.cfg
    want = {k: v.numpy() for k, v in net.state_dict().items()}
    assert list(tensors) == list(want)
    for k, a in want.items():
        assert np.array_equal(tensors[k], a), k
    # A policy built from the file plays like the checkpoint. (Not bit for bit: numpy's float32
    # matrix products round differently depending on where the arrays sit in memory.)
    ours, theirs = NumpyPolicy(net.cfg, dict(tensors)), NumpyPolicy.from_net(net)
    for st in record_states(theirs, "full", 12, seed=11, candidate_share=0.5):
        a, b = ours.distribution(st["obs"], st["mask"], st["cands"]), theirs.distribution(st["obs"], st["mask"], st["cands"])
        assert np.array_equal(a[0], b[0]) and int(np.argmax(a[1])) == int(np.argmax(b[1]))
        np.testing.assert_allclose(a[1], b[1], atol=1e-5)
        assert abs(a[2] - b[2]) < 1e-5


def test_the_weights_file_is_deterministic_and_rejects_other_files():
    net, _ = load_checkpoint(CHECKPOINT)
    data = weights_bytes(net, "full", "x.pt")
    assert data == weights_bytes(net, "full", "x.pt")
    assert data[:4] == b"HNDL" and len(data) % 4 == 0
    with pytest.raises(ValueError, match="not a Handel weights file"):
        read_weights(b"XXXX" + data[4:])
    with pytest.raises(ValueError, match="after the last tensor"):
        read_weights(data + b"\0\0\0\0")


def test_reference_games_have_logs_results_and_rl_seats(tmp_path):
    doc = record_games(CHECKPOINT, bot_games=1, rl_games=1)
    games = doc["games"]
    assert len(doc["random"]) == 10 and len(doc["board"]) == 40
    assert any("rl" in g["lineup"] for g in games) and any("rl" not in g["lineup"] for g in games)
    for g in games:
        assert g["log"] and g["result"]["agents"] == g["lineup"]
        assert "agent_stats" not in g["result"]
    # Monte Carlo rollout winners from positions of the first RL games (the play page's chart method).
    checks = [r for g in games for r in g.get("rollouts", [])]
    assert checks and all(len(r["winners"]) == 16 and r["round"] % 20 == 0 for r in checks)
    # RL in every seat of a four-player table.
    four = [g["lineup"] for g in games if "rl" in g["lineup"] and len(g["lineup"]) == 4]
    assert {lineup.index("rl") for lineup in four} == {0, 1, 2, 3}
    out = write_json_gz(doc, tmp_path / "g.json.gz")
    assert json.loads(gzip.decompress(out.read_bytes()))["games"][0]["log"] == games[0]["log"]
