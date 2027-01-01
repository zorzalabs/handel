"""Voices for the replay "Sonnet won't sell", made once with the ElevenLabs API.

Only this script talks to ElevenLabs. The website plays the files it leaves behind, so it
needs no key and calls nobody. Standard library only.

    python3 scripts/make_voices.py script           # the lines and their character count (free)
    python3 scripts/make_voices.py voices           # the account's plan and voices (free)
    python3 scripts/make_voices.py voices --try     # ... and say one word with each of them
    python3 scripts/make_voices.py samples          # one line from each candidate voice
    python3 scripts/make_voices.py generate         # every line, into viewer/voices/
    python3 scripts/make_voices.py check            # every line has its audio (free)

The key is read from ELEVENLABS_API_KEY in .env. Every command that costs credits prints the
characters and the estimated credits first, and stops if all generations so far plus this one
would pass MAX_CHARS. Results are cached by text, voice and model in runs/voices/ (not in git),
so nothing is paid for twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPLAY = ROOT / "viewer" / "replays" / "claude_phase3_seed1.json"
STREET = "Kielce"
SPEAKERS = {"opus-5.5": "opus", "sonnet-5.5": "sonnet"}
WORK = ROOT / "runs" / "voices"
OUT = ROOT / "viewer" / "voices"
AUDIO_LIST = OUT / "kielce.json"
AUDIO_LIST_FORMAT = "handel-voices/1"

API = "https://api.elevenlabs.io"
SPEECH_MODEL = "eleven_v4"
TRY_MODEL = "eleven_flash_v2_5"
AUDIO_FORMAT = "mp3_44100_64"
# Credits per character (GET /v1/models, 1 January 2027).
CREDITS = {SPEECH_MODEL: 1.0, TRY_MODEL: 0.5}
MAX_CHARS = 6000

# The one-minute version: the rounds "Listen" plays by default.
SHORT_ROUNDS = (3, 24, 29, 30)

# --- the script ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Line:
    id: str
    speaker: str  # "opus" or "sonnet"
    round: int  # as the viewer counts them, from 1
    frame: int  # the replay moment this line belongs to
    kind: str  # "propose", "counter", "accept" or "reject"
    text: str  # what the model wrote: the caption
    spoken: str  # the same line, written the way it should be read out
    promises: tuple[str, ...] = ()  # part of the offer's terms, never spoken


def spoken_text(text: str, players: list[dict]) -> str:
    """Spell out what a voice would stumble over: "fl" is florins, "P0" is a player's name."""
    text = re.sub(r"(?<=\d) fl (?=street)", " florin ", text)  # "a 110 florin street"
    text = re.sub(r"(?<=\d) fl\b", " florins", text)
    names = [p["name"].split("-")[0].capitalize() for p in players]
    return re.sub(r"\bP([0-3])\b", lambda m: names[int(m[1])], text)


def extract_script(doc: dict, street: str = STREET, speakers: dict[str, str] = SPEAKERS) -> list[Line]:
    """Every message between the two speakers in negotiations about the street, in order."""
    players = doc["meta"]["players"]
    who = {i: speakers[p["name"]] for i, p in enumerate(players) if p["name"] in speakers}
    lines: list[Line] = []
    for n in doc["negotiations"]:
        if set(n["between"]) != set(who) or not any(street in s["terms"] for s in n["steps"]):
            continue
        for x in [*n["steps"], *([n["reply"]] if n["reply"] else [])]:
            if not x["message"]:
                continue
            speaker = who[x["p"]]
            lines.append(Line(f"{len(lines) + 1:02d}-{speaker}", speaker, n["round"] + 1, x["frame"],
                              x["kind"], x["message"], spoken_text(x["message"], players),
                              tuple(x.get("promises", ()))))
    return lines


def extract_ending(doc: dict, loser: str = "sonnet-5.5") -> dict:
    """The closing caption: when the player who would not sell goes bankrupt, and who wins."""
    names = [p["name"] for p in doc["meta"]["players"]]
    seat = names.index(loser)
    frame = next(i for i, f in enumerate(doc["frames"])
                 if any(e["k"] == "bankrupt" and e["p"] == seat for e in f["events"]))
    shown = [n.split("-")[0].capitalize() for n in names]
    number = doc["frames"][frame]["round"] + 1
    return {"frame": frame, "round": number,
            "text": f"{shown[seat]} goes bankrupt in round {number}. {shown[doc['meta']['winner']]} wins the game."}


def load_replay() -> dict:
    return json.loads(REPLAY.read_text(encoding="utf-8"))


def load_script() -> list[Line]:
    return extract_script(load_replay())


# --- candidate voices ---------------------------------------------------------------------

# ElevenLabs' own default voices: the only ones the API gives a free account (Voice Library
# voices and creating voices through the API both need a paid plan). They officially expired on
# 31 December 2026 and can stop at any time in 2027. `voices --try` shows which still answer.
CANDIDATES = {
    "opus": {"George": "JBFqnCBsd6RMkjVDRZzb", "Eric": "cjVigY5qzO86Huf0OWal", "Charlie": "IKne3meq5aSn9XLyUdCD"},
    "sonnet": {"Alice": "Xb7hH8MSUJpSbSDYk0k2", "Sarah": "EXAVITQu4vr4xnSDxMaL", "Bill": "pqHfZKP75CvOlQylNhV4"},
}
CHOSEN = {"opus": "George", "sonnet": "Alice"}
# Real lines from the script, so a chosen voice's sample is reused later.
SAMPLE_LINES = {"opus": "Straight cash: 250 fl", "sonnet": "Not selling Kielce. Handing over the full Polder set for Groningen"}


def sample_text(speaker: str, lines: list[Line]) -> str:
    return next(x.spoken for x in lines if x.speaker == speaker and x.text.startswith(SAMPLE_LINES[speaker]))


# --- ElevenLabs ---------------------------------------------------------------------------


def read_key() -> str:
    env = ROOT / ".env"
    for raw in env.read_text(encoding="utf-8").splitlines() if env.is_file() else []:
        name, _, value = raw.strip().removeprefix("export ").partition("=")
        if name.strip() == "ELEVENLABS_API_KEY" and value.strip().strip("\"'"):
            return value.strip().strip("\"'")
    raise SystemExit("ELEVENLABS_API_KEY is missing or empty in .env")


class ApiError(Exception):
    pass


def call(key: str, path: str, body: dict | None = None) -> bytes:
    req = urllib.request.Request(API + path, headers={"xi-api-key": key, "Content-Type": "application/json"},
                                 data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise ApiError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}".replace(key, "***")) from None


def credits_used(key: str) -> int:
    return json.loads(call(key, "/v1/user/subscription"))["character_count"]


def cache_key(text: str, voice: str, model: str) -> str:
    return hashlib.sha256("\0".join((text, voice, model)).encode()).hexdigest()[:20]


class Ledger:
    """Every paid generation so far, so the limit covers all runs together."""

    def __init__(self, path: Path = WORK / "ledger.json"):
        self.path = path
        self.rows: list[dict] = json.loads(path.read_text()) if path.is_file() else []

    @property
    def chars(self) -> int:
        return sum(r["chars"] for r in self.rows)

    def add(self, what: str, model: str, chars: int) -> None:
        self.rows.append({"what": what, "model": model, "chars": chars})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.rows, ensure_ascii=False, indent=1))

    def announce(self, chars: int, model: str) -> None:
        """Print what a run will cost, and stop it if it would pass the limit."""
        total = self.chars + chars
        print(f"This run: {chars:,} characters with {model}, about {chars * CREDITS[model]:,.0f} credits. "
              f"All runs: {total:,} of {MAX_CHARS:,} characters.")
        if total > MAX_CHARS:
            raise SystemExit("Stopped: that is over the limit. Nothing was generated.")


# --- commands -----------------------------------------------------------------------------


def cmd_script(_: argparse.Namespace) -> None:
    lines = load_script()
    for x in lines:
        print(f"{x.id:<10} round {x.round:<3} frame {x.frame:<4} {x.kind:<8} {x.spoken}")
    unique = {(x.speaker, x.spoken) for x in lines}
    print(f"\n{len(lines)} lines, {sum(len(x.spoken) for x in lines):,} characters spoken "
          f"({sum(len(x.text) for x in lines):,} as written).")
    chars = sum(len(t) for _, t in unique)
    print(f"{len(unique)} different lines to generate: {chars:,} characters, "
          f"about {chars * CREDITS[SPEECH_MODEL]:,.0f} credits with {SPEECH_MODEL}.")


def cmd_voices(args: argparse.Namespace) -> None:
    key = read_key()
    sub = json.loads(call(key, "/v1/user/subscription"))
    print(f"Plan {sub['tier']}: {sub['character_count']:,} of {sub['character_limit']:,} credits used, "
          f"{sub['voice_slots_used']} of {sub['voice_limit']} voice slots used.")
    voices = json.loads(call(key, "/v2/voices?page_size=100"))["voices"]
    text = "No."
    if args.try_voices:
        ledger = Ledger()
        ledger.announce(len(text) * len(voices), TRY_MODEL)
    for v in voices:
        note = ""
        if args.try_voices:
            try:
                audio = call(key, f"/v1/text-to-speech/{v['voice_id']}?output_format=mp3_22050_32",
                             {"text": text, "model_id": TRY_MODEL})
                ledger.add(f"try {v['name']}", TRY_MODEL, len(text))
                note = f"works ({len(audio):,} bytes)"
            except ApiError as e:
                note = str(e)
        print(f"{v['voice_id']}  {v['category']:<10} {v['name']:<46} {note}")


def speech_file(text: str, voice: str) -> Path:
    return WORK / "cache" / f"{cache_key(text, voice, SPEECH_MODEL)}.mp3"


def generate(items: list[tuple[str, str, str]]) -> None:
    """Make the audio for (name, text, voice id) items that are not in the cache yet."""
    missing = {speech_file(text, voice): (name, text, voice) for name, text, voice in items
               if not speech_file(text, voice).is_file()}
    if not missing:
        print("Everything is in the cache. Nothing to generate.")
        return
    ledger = Ledger()
    ledger.announce(sum(len(text) for _, text, _ in missing.values()), SPEECH_MODEL)
    key = read_key()
    for path, (name, text, voice) in missing.items():
        audio = call(key, f"/v1/text-to-speech/{voice}?output_format={AUDIO_FORMAT}",
                     {"text": text, "model_id": SPEECH_MODEL, "language_code": "en", "seed": 1})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(audio)
        ledger.add(name, SPEECH_MODEL, len(text))
        print(f"{name}: {len(text)} characters, {len(audio) / 1000:.0f} kB")


def cmd_samples(_: argparse.Namespace) -> None:
    lines = load_script()
    items = [(f"{speaker}-{name.lower()}", sample_text(speaker, lines), voice)
             for speaker, options in CANDIDATES.items() for name, voice in options.items()]
    generate(items)
    samples = WORK / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    for name, text, voice in items:
        (samples / f"{name}.mp3").write_bytes(speech_file(text, voice).read_bytes())
    print(f"{len(items)} samples in {samples.relative_to(ROOT)}/")


def mp3_seconds(path: Path) -> float:
    """Length of a constant-bitrate mp3 (AUDIO_FORMAT ends in its kbit/s)."""
    return round(path.stat().st_size * 8 / (int(AUDIO_FORMAT.rsplit("_", 1)[1]) * 1000), 2)


def cmd_generate(_: argparse.Namespace) -> None:
    lines = load_script()
    voices = {speaker: CANDIDATES[speaker][name] for speaker, name in CHOSEN.items()}
    generate([(x.id, x.spoken, voices[x.speaker]) for x in lines])
    seats = {SPEAKERS[p["name"]]: i for i, p in enumerate(load_replay()["meta"]["players"]) if p["name"] in SPEAKERS}
    folder = OUT / AUDIO_LIST.stem
    folder.mkdir(parents=True, exist_ok=True)
    files: dict[Path, str] = {}  # a line said twice word for word shares one file
    rows = []
    for x in lines:
        cached = speech_file(x.spoken, voices[x.speaker])
        if cached not in files:
            files[cached] = f"{folder.name}/{x.id}.mp3"
            (OUT / files[cached]).write_bytes(cached.read_bytes())
        row = {"id": x.id, "speaker": x.speaker, "round": x.round, "frame": x.frame, "kind": x.kind,
               "text": x.text, "spoken": x.spoken, "audio": files[cached], "seconds": mp3_seconds(cached)}
        rows.append(row | ({"promises": list(x.promises)} if x.promises else {}))
    AUDIO_LIST.write_text(json.dumps({
        "format": AUDIO_LIST_FORMAT, "replay": REPLAY.name, "attribution": "elevenlabs.io", "model": SPEECH_MODEL,
        "voices": {k: {"name": CHOSEN[k], "voice_id": v, "seat": seats[k]} for k, v in voices.items()}, "short_rounds": SHORT_ROUNDS,
        "ending": extract_ending(load_replay()), "lines": rows,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    cmd_check(_)


def problems(lines: list[Line], doc: dict, root: Path = OUT) -> list[str]:
    """What is wrong with the audio list, compared with the script from the replay."""
    found = []
    rows = {r["id"]: r for r in doc["lines"]}
    if [r["id"] for r in doc["lines"]] != [x.id for x in lines]:
        found.append("the audio list and the script do not have the same lines in the same order")
    for x in lines:
        r = rows.get(x.id)
        if r is None:
            found.append(f"{x.id}: not in the audio list")
            continue
        same = (r["speaker"], r["round"], r["frame"], r["text"], r["spoken"], tuple(r.get("promises", ())))
        if same != (x.speaker, x.round, x.frame, x.text, x.spoken, x.promises):
            found.append(f"{x.id}: differs from the replay")
        path = root / r["audio"]
        if not path.is_file() or path.stat().st_size < 4000:
            found.append(f"{x.id}: {r['audio']} is missing or empty")
        elif not 6 <= len(x.spoken) / r["seconds"] <= 30:
            found.append(f"{x.id}: {r['seconds']} s is an odd length for {len(x.spoken)} characters")
    used = {r["audio"] for r in doc["lines"]}
    found += [f"{p.name}: no line uses it" for p in (root / AUDIO_LIST.stem).glob("*.mp3")
              if f"{AUDIO_LIST.stem}/{p.name}" not in used]
    return found


def cmd_check(_: argparse.Namespace) -> None:
    lines = load_script()
    doc = json.loads(AUDIO_LIST.read_text(encoding="utf-8"))
    found = problems(lines, doc)
    if doc["ending"] != extract_ending(load_replay()):
        found.append("the ending differs from the replay")
    if found:
        raise SystemExit("\n".join(found))
    files = {r["audio"] for r in doc["lines"]}
    size = sum((OUT / f).stat().st_size for f in files)
    print(f"All {len(lines)} lines have audio: {len(files)} files, {size / 1e6:.2f} MB, "
          f"{sum(r['seconds'] for r in doc['lines']):.0f} s in full.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("script").set_defaults(run=cmd_script)
    v = sub.add_parser("voices")
    v.add_argument("--try", dest="try_voices", action="store_true")
    v.set_defaults(run=cmd_voices)
    sub.add_parser("samples").set_defaults(run=cmd_samples)
    sub.add_parser("generate").set_defaults(run=cmd_generate)
    sub.add_parser("check").set_defaults(run=cmd_check)
    args = ap.parse_args(argv)
    try:
        args.run(args)
    except ApiError as e:
        sys.exit(f"ElevenLabs: {e}")


if __name__ == "__main__":
    main()
