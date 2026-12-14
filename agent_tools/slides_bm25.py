"""Tiny pure-Python BM25F-style index for the slide corpus (no dependencies).

Documents are slides with weighted fields. A term's weighted frequency in a document is
sum(field_weight * tf_in_field), and the document length is the weighted token count, so a hit
in the title counts more than a hit in the body (BM25F-lite). Tokenisation is shared by indexing
and querying: lower-casing, splitting on non-alphanumerics, joining hyphenated words as an extra
token (k-means -> k, means, kmeans), British->American spelling (-isation -> -ization) and a light
suffix stemmer. Keywords are indexed in their own heavily weighted field, which is the index-time
synonym expansion: a slide whose keywords say "cost function, loss, error function" is found by
any of those words even if its text uses only one.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

FIELD_WEIGHTS = {
    "title": 3.0,
    "keywords": 2.5,
    "summary": 1.5,
    "context": 1.2,   # deck title, topic and subtopic titles, equation canonical names
    "text": 1.0,      # slide text, image descriptions and text, LaTeX, inferred explanation, notes
}
K1, B = 1.2, 0.75

STOPWORDS = set("""
a an and are as at be been but by can could did do does doing for from had has have how i if in into is
it its me my of on or our so than that the their them then there these they this to was we were what
when where which who why will with would you your yours about also just should does using use used
slide slides lecture show shows shown explain explained mean means
see seen saw first again
""".split()) - {"means"}  # "means" matters (k-means)

_SPLIT = re.compile(r"[^0-9a-zA-Zα-ωΑ-Ω]+")


def stem(w: str) -> str:
    if len(w) <= 3 or w.isdigit():
        return w
    for a, b in (("isations", "ization"), ("isation", "ization"), ("ising", "izing"), ("ised", "ized"),
                 ("ises", "izes"), ("ise", "ize")):
        if w.endswith(a) and len(w) - len(a) >= 3:
            w = w[: -len(a)] + b
            break
    if w.endswith("ization"):
        w = w[:-7] + "iz"
    elif w.endswith("ies") and len(w) > 5:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ing") and len(w) - 3 >= 4:
        w = w[:-3]
    elif w.endswith("ed") and len(w) - 2 >= 4:
        w = w[:-2]
    elif w.endswith("es") and len(w) - 2 >= 4 and w[-3] in "sxz":
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is", "as")) and len(w) > 4:
        w = w[:-1]
    if w.endswith("ize"):
        w = w[:-1]
    elif w.endswith("e") and len(w) >= 5:
        w = w[:-1]
    return w


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    if not text:
        return []
    out = []
    for chunk in re.split(r"\s+", text.lower()):
        parts = [p for p in _SPLIT.split(chunk) if p]
        if len(parts) > 1 and all(p.isalpha() for p in parts) and len("".join(parts)) <= 25:
            out.append(stem("".join(parts)))  # k-means -> kmeans, back-propagation -> backpropagation
        for p in parts:
            if drop_stop and p in STOPWORDS:
                continue
            if len(p) == 1 and not p.isalnum():
                continue
            out.append(stem(p))
    return out


def build(docs: list[dict]) -> dict:
    """docs: [{"id": ..., "fields": {field: text}}] -> serialisable index."""
    postings: dict[str, list[list]] = {}
    lengths = []
    for i, d in enumerate(docs):
        tf: Counter = Counter()
        length = 0.0
        for f, text in d["fields"].items():
            w = FIELD_WEIGHTS.get(f, 1.0)
            toks = tokenize(text)
            length += w * len(toks)
            for t in toks:
                tf[t] += w
        lengths.append(round(length, 2))
        for t, v in tf.items():
            postings.setdefault(t, []).append([i, round(v, 2)])
    n = len(docs)
    return {
        "format": "bm25f-lite/1",
        "params": {"k1": K1, "b": B, "field_weights": FIELD_WEIGHTS},
        "n_docs": n,
        "avg_len": (sum(lengths) / n) if n else 0.0,
        "doc_ids": [d["id"] for d in docs],
        "doc_len": lengths,
        "postings": dict(sorted(postings.items())),
    }


def save(index: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def search(index: dict, query: str, k: int = 10, allowed: set[int] | None = None) -> list[tuple[str, float]]:
    n, avg = index["n_docs"], index["avg_len"] or 1.0
    k1, b = index["params"]["k1"], index["params"]["b"]
    terms = list(dict.fromkeys(tokenize(query)))  # unique, keep order
    scores: dict[int, float] = {}
    for t in terms:
        plist = index["postings"].get(t)
        if not plist:
            continue
        idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
        for i, tf in plist:
            if allowed is not None and i not in allowed:
                continue
            dl = index["doc_len"][i]
            scores[i] = scores.get(i, 0.0) + idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg))
    best = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return [(index["doc_ids"][i], round(s, 3)) for i, s in best]
