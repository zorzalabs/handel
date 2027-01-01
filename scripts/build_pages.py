"""Build the static replay site for GitHub Pages.

Copies the viewer (index.html, winchart.js, app.js, style.css), its Listen mode (listen.js,
built with Node first, listen.css and the recorded voices), the social preview image
(docs/social-preview.png, which the Open Graph tags in index.html point at) and
the games listed in viewer/replays/showcase.json into an output folder, with a
replays/index.json that lists only those games, and the play page (web/dist/play, built
with Node first) into play/. Standard library only.

    (cd web && npm ci && npm run build:play && npm run build:listen)
    python3 scripts/build_pages.py _site
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIEWER = ROOT / "viewer"
SOCIAL_PREVIEW = ROOT / "docs" / "social-preview.png"
PLAY = ROOT / "web" / "dist" / "play"
FORMAT = "handel-replay/1"


def build(out: Path) -> list[dict]:
    if not (PLAY / "index.html").is_file() or not (PLAY / "play.js").is_file():
        raise SystemExit(f"{PLAY} is missing: build the play page first (cd web && npm run build:play)")
    if not (VIEWER / "listen.js").is_file():
        raise SystemExit("viewer/listen.js is missing: build Listen mode first (cd web && npm run build:listen)")
    showcase = json.loads((VIEWER / "replays" / "showcase.json").read_text(encoding="utf-8"))
    if not showcase:
        raise SystemExit("showcase.json lists no games")
    if out.exists():
        shutil.rmtree(out)
    (out / "replays").mkdir(parents=True)
    for name in ("index.html", "winchart.js", "app.js", "style.css", "listen.js", "listen.css"):
        shutil.copy2(VIEWER / name, out / name)
    shutil.copy2(SOCIAL_PREVIEW, out / SOCIAL_PREVIEW.name)
    slugs = set()
    for g in showcase:
        for key in ("slug", "file", "title", "blurb"):
            if not g.get(key):
                raise SystemExit(f"showcase entry {g!r} has no {key}")
        if g["slug"] in slugs:
            raise SystemExit(f"duplicate slug {g['slug']}")
        slugs.add(g["slug"])
        src = VIEWER / "replays" / g["file"]
        doc = json.loads(src.read_text(encoding="utf-8"))
        if doc.get("format") != FORMAT or not doc.get("frames"):
            raise SystemExit(f"{src} is not a {FORMAT} replay")
        rounds = {f["round"] for f in doc["frames"]}
        for m in g.get("moments", []):
            if m["round"] - 1 not in rounds:  # moments use the viewer's round numbers, from 1
                raise SystemExit(f"{g['slug']}: moment round {m['round']} is not in the replay")
            if m.get("find"):
                said = [x.get("message", "") for n in doc["negotiations"] if n["round"] == m["round"] - 1
                        for x in [*n["steps"], *([n["reply"]] if n["reply"] else [])]]
                if not any(m["find"].lower() in t.lower() for t in said):
                    raise SystemExit(f"{g['slug']}: no message in round {m['round']} contains {m['find']!r}")
        shutil.copy2(src, out / "replays" / g["file"])
    shutil.copy2(VIEWER / "replays" / "showcase.json", out / "replays" / "showcase.json")
    index = [{"file": g["file"], "title": g["title"]} for g in showcase]
    (out / "replays" / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    for voices in sorted((VIEWER / "voices").glob("*.json")):
        for line in json.loads(voices.read_text(encoding="utf-8"))["lines"]:
            if not (voices.parent / line["audio"]).is_file():
                raise SystemExit(f"{voices.name}: {line['audio']} is missing")
    shutil.copytree(VIEWER / "voices", out / "voices", ignore=shutil.ignore_patterns(".DS_Store"))
    shutil.copytree(PLAY, out / "play", ignore=shutil.ignore_patterns("*.map"))
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return showcase


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "_site")
    games = build(target)
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1e6
    print(f"{len(games)} games -> {target} ({size:.1f} MB)")
