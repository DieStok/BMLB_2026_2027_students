"""Shared helpers for the BMLB slide-search tool (student copy: paths and JSON loading, standard library only)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
TRANSCRIPTS = TOOLS / "slide_transcripts"
COURSE_INDEX = TRANSCRIPTS / "course_index.json"
SLIDES_JSONL = TRANSCRIPTS / "slides.jsonl"
LEARNING_GOALS_JSON = TRANSCRIPTS / "learning_goals.json"
BM25_INDEX = TOOLS / "index" / "bm25_index.json"
SLIDE_ID_RE = re.compile(r"^(D[0-6]\.[0-9a-z]+):s(\d{3})$")


def day_file(day: int) -> Path:
    return TRANSCRIPTS / f"Day{day}.json"


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def load_day(day: int) -> dict:
    p = day_file(day)
    return load_json(p) if p.exists() else {"day": day, "decks": []}


@lru_cache(maxsize=None)
def decks_by_id() -> dict[str, dict]:
    """deck id -> full deck (topics + slides), in course order, read from Day0.json .. Day6.json."""
    return {d["deck_id"]: d for day in range(7) for d in load_day(day).get("decks", [])}


def load_deck(deck_id: str) -> dict | None:
    return decks_by_id().get(deck_id)


def rel(path: Path) -> str:
    """Path relative to the repo root (for messages), or absolute if outside it."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def compress_positions(positions) -> str:
    """[1,2,3,5,7,8] -> '1-3,5,7-8'."""
    ps = sorted(set(int(p) for p in positions))
    out, i = [], 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[j] + 1:
            j += 1
        out.append(str(ps[i]) if i == j else f"{ps[i]}-{ps[j]}")
        i = j + 1
    return ",".join(out)
