#!/usr/bin/env python3
"""Search the BMLB lecture-slide transcripts (compact, agent-friendly output).

Usage (from the repo root):
  uv run --no-sync python agent_tools/slides_search.py search "how do I choose k in k-means" [--day 4] [--deck D4.1] [-k 10] [--json]
  uv run --no-sync python agent_tools/slides_search.py show D4.1:s023        # full slide; also D4.1:23
  uv run --no-sync python agent_tools/slides_search.py equations [--name sigmoid] [--all]
  uv run --no-sync python agent_tools/slides_search.py concepts ["gradient descent"]
  uv run --no-sync python agent_tools/slides_search.py deck D4.1             # table of contents
  uv run --no-sync python agent_tools/slides_search.py days                  # one line per day
  uv run --no-sync python agent_tools/slides_search.py exam                  # exam/grading statements
  uv run --no-sync python agent_tools/slides_search.py goals [--day 2] [--json]   # course learning goals
  uv run --no-sync python agent_tools/slides_search.py goal LG-D2-L4-05 [--json]  # goal + its slides + practice prompts
`search` also returns learning goals (ids LG-..., type=goal) from the same BM25 index; --type slide|goal
restricts the hits. To quiz a student: `goal ID` gives practice prompts with answer outlines and the slides
that hold the answers (learning goals: slide_transcripts/learning_goals.json).
Every hit ends with a pointer to the source PDF page (path#page=N) to show students.
Hits flagged ERRATA carry a probable error printed on the slide (see `show`); OUTDATED ones may not
match the current course edition. Tell students when you cite such a slide.
For exact strings, grep agent_tools/slide_transcripts/slides.jsonl (one slide per line).
search/equations/exam read slides.jsonl, the BM25 index and course_index.json; show/deck read
slide_transcripts/Day0.json .. Day6.json. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap

import slides_bm25
from slides_common import (BM25_INDEX, COURSE_INDEX, LEARNING_GOALS_JSON, SLIDE_ID_RE, SLIDES_JSONL,
                           compress_positions, decks_by_id, load_deck, load_json, rel)

EXAM_FLAG = {"examinable": "exam", "logic_examinable": "exam: logic/pseudocode", "not_examinable": "NOT on exam"}


def need(path, how: str = ""):
    if not path.exists():
        sys.exit(f"{rel(path)} not found; get the latest course materials (git pull / update_materials)")


def load_records() -> dict[str, dict]:
    need(SLIDES_JSONL, "index")
    recs = {}
    with open(SLIDES_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs[r["id"]] = r
    return recs


def one_line(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def snippet(rec: dict, query: str, width: int = 220) -> str:
    """Window of the slide's summary/text/images around the densest cluster of query terms."""
    qterms = set(slides_bm25.tokenize(query))
    best, best_score = "", -1
    for field in ("summary", "text", "images", "inferred_explanation"):
        val = rec.get(field)
        val = " | ".join(val) if isinstance(val, list) else (val or "")
        val = one_line(val)
        if not val:
            continue
        words = val.split(" ")
        stems = [set(slides_bm25.tokenize(w, drop_stop=False)) for w in words]
        win = 32
        for i in range(0, max(1, len(words) - win + 1), 4):
            sc = sum(1 for st in stems[i:i + win] if st & qterms) + (0.5 if field == "summary" else 0)
            if sc > best_score:
                best_score, best = sc, " ".join(words[i:i + win])
    if len(best) > width:
        best = best[: width - 3] + "..."
    return best


def fmt_hit(rank: int, score: float, r: dict, query: str) -> str:
    head = f"{rank:>2}. {r['id']}  [{score:.1f}] Day {r['day']} | {r['deck']} p{r['position']} | {one_line(r['title'])}"
    ctx = " > ".join(x for x in (r.get("topic"), r.get("subtopic")) if x)
    lines = [head]
    if ctx:
        lines.append(f"    {ctx}")
    sn = snippet(r, query)
    if sn:
        lines.append(f"    {sn}")
    extra = []
    if r.get("equations"):
        extra.append("eq: " + ", ".join(sorted({e['name'] for e in r['equations'] if e.get('name')})))
    if r.get("exam_relevant"):
        extra.append("EXAM")
    if r.get("errata"):
        extra.append("ERRATA")
    if r.get("outdated_note"):
        extra.append("OUTDATED")
    lines.append(f"    -> {r['source']}" + (f"   ({'; '.join(extra)})" if extra else ""))
    return "\n".join(lines)


def load_goals() -> dict[str, dict]:
    if not LEARNING_GOALS_JSON.exists():
        return {}
    return {g["goal_id"]: g for g in load_json(LEARNING_GOALS_JSON).get("goals", [])}


def ref_ids(ref: dict) -> list[str]:
    a, _, b = ref["slides"].partition("-")
    return [f"{ref['deck_id']}:s{p:03d}" for p in range(int(a), int(b or a) + 1)]


def fmt_goal_hit(rank: int, score: float, g: dict) -> str:
    first = one_line(g["text"].splitlines()[0])
    refs = ", ".join(f"{r['deck_id']}:{r['slides']}" for r in g.get("slide_refs", []) if r["role"] == "primary")
    lines = [f"{rank:>2}. {g['goal_id']}  [{score:.1f}] GOAL | {g['part']} {g['section']} | "
             f"{EXAM_FLAG[g['exam_relevance']]}", f"    {first[:200]}"]
    lines.append(f"    -> slides {refs or '-'}; practice prompts: slides_search.py goal {g['goal_id']}")
    return "\n".join(lines)


def cmd_search(a) -> int:
    need(BM25_INDEX, "index")
    recs = load_records()
    goals = load_goals()
    index = slides_bm25.load(BM25_INDEX)

    def ok(did: str) -> bool:
        if did in recs:
            r = recs[did]
            return a.type != "goal" and (a.day is None or r["day"] == a.day) and (not a.deck or r["deck"] == a.deck)
        g = goals.get(did)
        return g is not None and a.type != "slide" and not a.deck and (a.day is None or g.get("day") == a.day)

    allowed = None
    if a.day is not None or a.deck or a.type != "all" or any(d not in recs for d in index["doc_ids"]):
        allowed = {i for i, did in enumerate(index["doc_ids"]) if ok(did)}
    hits = slides_bm25.search(index, a.query, k=a.k, allowed=allowed)
    if a.json:
        out = []
        for did, s in hits:
            if did in recs:
                out.append({"score": s, "type": "slide", **{k: recs[did][k] for k in (
                    "id", "day", "deck", "position", "title", "topic", "subtopic", "summary", "source")}})
            else:
                g = goals[did]
                out.append({"score": s, "type": "goal", "id": did, "day": g.get("day"), "section": g["section"],
                            "text": g["text"], "exam_relevance": g["exam_relevance"],
                            "slide_refs": [f"{r['deck_id']}:{r['slides']}" for r in g.get("slide_refs", [])]})
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0
    if not hits:
        print(f"no hits for {a.query!r}; try other words, or grep {rel(SLIDES_JSONL)}")
        return 1
    for i, (did, s) in enumerate(hits, 1):
        print(fmt_hit(i, s, recs[did], a.query) if did in recs else fmt_goal_hit(i, s, goals[did]))
    return 0


def cmd_goals(a) -> int:
    goals = load_goals()
    if not goals:
        need(LEARNING_GOALS_JSON)
    sel = [g for g in goals.values() if a.day is None or g.get("day") == a.day]
    if a.json:
        print(json.dumps(sel, ensure_ascii=False, indent=1))
        return 0
    section = None
    for g in sel:
        if (g["part"], g["section"]) != section:
            section = (g["part"], g["section"])
            print(f"{g['part']} | {g['section']} ({g['section_type']}, {EXAM_FLAG[g['exam_relevance']]})")
        n = sum(len(ref_ids(r)) for r in g.get("slide_refs", []))
        print(f"  {g['goal_id']:<16} {n:>3} sl  {one_line(g['text'].splitlines()[0])[:95]}")
    return 0


def cmd_goal(a) -> int:
    goals = load_goals()
    g = goals.get(a.goal_id.strip())
    if g is None:
        sys.exit(f"unknown goal id {a.goal_id!r}; list them with: slides_search.py goals")
    if a.json:
        print(json.dumps(g, ensure_ascii=False, indent=1))
        return 0
    recs = load_records() if SLIDES_JSONL.exists() else {}
    print(f"{g['goal_id']}  {g['part']} | {g['section']} | {g['section_type']} | {EXAM_FLAG[g['exam_relevance']]}")
    print("goal:")
    for ln in g["text"].splitlines():
        print("  " + ln)
    print(f"exam: {g['exam_relevance_note']}")
    if g.get("parent_goal_id"):
        print(f"part of: {g['parent_goal_id']}")
    if g.get("link_note"):
        print(f"note: {one_line(g['link_note'])}")
    for r in g.get("slide_refs", []):
        print(f"slides {r['deck_id']}:{r['slides']} ({r['role']})" + (f" - {r['note']}" if r.get("note") else ""))
        for sid in ref_ids(r):
            rec = recs.get(sid)
            if not rec or rec.get("type") in ("build_step", "repeat"):
                continue
            flags = "".join([" ERRATA" if rec.get("errata") else "", " OUTDATED" if rec.get("outdated_note") else ""])
            print(f"  {sid} {one_line(rec['title'])[:60]}{flags} | {one_line(rec.get('summary', ''))[:150]}")
        src = recs.get(ref_ids(r)[0], {}).get("source")
        if src:
            print(f"  -> {src}")
    for pr in g.get("practical_refs", []):
        print(f"practical: {pr['notebook']}" + (f" ({pr['exercise']})" if pr.get("exercise") else ""))
    for i, p in enumerate(g.get("practice_prompts", []), 1):
        print(f"practice {i}: {p['question']}")
        print(f"  answer outline: {p['answer_outline']}")
        if p.get("grounded_in"):
            print(f"  slides: {', '.join(p['grounded_in'])}")
    return 0


def normalise_slide_id(s: str) -> str:
    m = re.fullmatch(r"(D[0-6]\.[0-9a-z]+):(?:s|p)?(\d+)", s.strip())
    if not m:
        sys.exit(f"not a slide id: {s!r} (expected e.g. D2.3:s045 or D2.3:45)")
    return f"{m.group(1)}:s{int(m.group(2)):03d}"


def find_slide(sid: str):
    deck_id = SLIDE_ID_RE.match(sid).group(1)
    deck = load_deck(deck_id)
    if deck is None:
        sys.exit(f"unknown deck {deck_id}; known: {' '.join(decks_by_id())}")
    for s in deck.get("slides", []):
        if s.get("slide_id") == sid:
            return deck, s
    sys.exit(f"{sid} not found in deck {deck_id} ({deck.get('n_slides')} pages)")


def print_slide(deck: dict, s: dict, indent: str = "") -> None:
    def out(line: str = "") -> None:
        print(indent + line if line else "")

    def block(label: str, val: str) -> None:
        val = (val or "").strip()
        if not val:
            return
        lines = val.splitlines()
        if len(lines) == 1 and len(label) + len(val) < 100:
            out(f"{label}: {val}")
        else:
            out(f"{label}:")
            for ln in lines:
                for w in textwrap.wrap(ln, 110) or [""]:
                    out("  " + w)

    sub = {st["subtopic_id"]: (t["title"], st["title"]) for t in deck.get("topics", []) for st in t.get("subtopics", [])}
    t, st = sub.get(s.get("subtopic_id"), ("?", "?"))
    out(f"{s['slide_id']}  Day {deck['day']} | {deck['deck_id']} {deck.get('title', '')} | page {s['position']}/"
        f"{deck.get('n_slides')} | {s.get('slide_type')}" + (" | EXAM" if s.get("exam_relevant") else ""))
    out(f"source: {deck['source_file']}#page={s['position']}")
    out(f"topic: {t} > {st} ({s.get('subtopic_id')})")
    out(f"title: {s.get('title', '')}")
    for k in ("adds", "summary", "text", "inferred_explanation"):
        block(k, s.get(k, ""))
    for x in s.get("errata", []) or []:
        block("ERRATUM (probable error on the slide)", x)
    note = s.get("outdated_note") or deck.get("outdated_note")
    if note:
        block("OUTDATED", note)
    for im in s.get("images", []) or []:
        block(f"image {im['image_id'].rsplit(':', 1)[1]} ({im.get('image_type')})"
              + (" [content not recoverable from the PDF]" if im.get("content_unrecoverable") else ""),
              im.get("description", ""))
        if im.get("text_in_image"):
            block("  text_in_image", im["text_in_image"])
        if im.get("relation_to_text"):
            block("  relation_to_text", im["relation_to_text"])
    for e in s.get("equations", []) or []:
        flags = "".join([" (worked example)" if e.get("worked_example") else "",
                         " (not printed on the slide)" if e.get("printed_on_slide") is False else ""])
        out(f"equation {e['equation_id'].rsplit(':', 1)[1]} [{e.get('canonical_name')}]{flags}: {e.get('latex')}")
        block("  meaning", e.get("meaning", ""))
        if e.get("symbols"):
            out("  symbols: " + "; ".join(e["symbols"]))
    if s.get("keywords"):
        out("keywords: " + ", ".join(s["keywords"]))
    if s.get("learning_goal_ids"):
        out("learning goals: " + ", ".join(s["learning_goal_ids"]))
    for c in s.get("concept_links", []) or []:
        out(f"link: {c.get('relation')} '{c.get('concept')}' -> {c.get('target_deck_id')}"
            + (f" p{c['target_slides']}" if c.get("target_slides") else "")
            + (f" ({c['note']})" if c.get("note") else ""))


def cmd_show(a) -> int:
    sid = normalise_slide_id(a.slide_id)
    deck, s = find_slide(sid)
    if a.json:
        print(json.dumps(s, ensure_ascii=False, indent=1))
        return 0
    print_slide(deck, s)
    if s.get("same_content_as"):
        tdeck, ts = find_slide(s["same_content_as"])
        print(f"\n== complete content ({s.get('slide_type')} of {ts['slide_id']}):")
        print_slide(tdeck, ts, indent="  ")
    return 0


def course_index():
    return load_json(COURSE_INDEX) if COURSE_INDEX.exists() else None


def cmd_equations(a) -> int:
    ci = course_index()
    if ci and ci.get("equation_overview"):
        entries = ci["equation_overview"]
    else:  # fall back to slides.jsonl
        recs = load_records()
        by: dict[str, dict] = {}
        for r in recs.values():
            for e in r.get("equations", []):
                if e.get("name"):
                    by.setdefault(e["name"], {"canonical_name": e["name"], "latex": e["latex"], "occurrences": []})
                    by[e["name"]]["occurrences"].append(r["id"])
        entries = list(by.values())
    if a.name:
        q = a.name.lower().replace(" ", "_")
        entries = [e for e in entries if q in e["canonical_name"]]
        if not entries:
            print(f"no equation matching {a.name!r}")
            return 1
        for e in entries:
            print(f"{e['canonical_name']}: {e.get('latex')}")
            for k in ("meaning", "topic_area"):
                if e.get(k):
                    print(f"  {k}: {one_line(e[k])}")
            if e.get("related_equations"):
                print("  related: " + ", ".join(e["related_equations"]))
            print("  occurrences: " + (", ".join(e.get("occurrences", [])) or "-"))
            if e.get("worked_examples"):
                print("  worked examples: " + ", ".join(e["worked_examples"]))
        return 0
    if not a.all:  # names that only occur as numeric worked examples are hidden by default
        entries = [e for e in entries if e.get("occurrences") or not e.get("worked_examples")]
    for e in entries:
        occ = e.get("occurrences", [])
        wk = e.get("worked_examples", [])
        first = (occ or wk or ["-"])[0].split("-")[0]
        print(f"{e['canonical_name']:<42} {n_slides_in(occ):>3} slides{f' +{n_slides_in(wk)} worked':<11} first {first:<12} "
              f"{one_line(e.get('latex', ''))[:60]}")
    if not a.all:
        print("(equations that only appear as numeric worked examples are hidden; --all shows them)")
    return 0


def n_slides_in(refs: list[str]) -> int:
    """Number of slides in refs like ['D1.1:s010-s012', 'D2.1:s004'] (ranges expanded)."""
    n = 0
    for r in refs:
        m = re.fullmatch(r"D[0-6]\.[0-9a-z]+:s(\d{3})(?:-s(\d{3}))?", r)
        n += (int(m.group(2)) - int(m.group(1)) + 1) if m and m.group(2) else 1
    return n


def cmd_concepts(a) -> int:
    ci = course_index()
    if not ci or not ci.get("concepts"):
        need(COURSE_INDEX, "course")
        print("course_index.json has no concepts yet")
        return 1
    entries = ci["concepts"]
    if a.name:
        q = a.name.lower()
        hits = [c for c in entries if q in c["concept"].lower() or any(q in x.lower() for x in c.get("aliases", []))]
        if not hits:
            print(f"no concept matching {a.name!r}; try: slides_search.py search {a.name!r}")
            return 1
        for c in hits:
            print(f"{c['concept']}" + (f"  (aka {', '.join(c['aliases'])})" if c.get("aliases") else ""))
            if c.get("description"):
                print(f"  {one_line(c['description'])}")
            print(f"  first introduced: {c.get('first_introduced', '-')}")
            if c.get("related_concepts"):
                print("  related: " + ", ".join(c["related_concepts"]))
            print("  occurrences: " + ", ".join(c.get("occurrences", [])))
        return 0
    for c in entries:
        print(f"{c['concept']:<40} first {c.get('first_introduced', '-'):<14} {n_slides_in(c.get('occurrences', []))} slides"
              + ("  *" if c.get("curated") else ""))
    return 0


def cmd_deck(a) -> int:
    deck = load_deck(a.deck_id)
    if deck is None:
        sys.exit(f"unknown deck id {a.deck_id}; known: {' '.join(decks_by_id())}")
    print(f"{deck['deck_id']}  Day {deck['day']} | {deck.get('title')} | {deck.get('learning_resource_type')} | "
          f"{deck.get('n_slides')} pages | {deck['source_file']}")
    if deck.get("summary"):
        for w in textwrap.wrap(one_line(deck["summary"]), 110):
            print("  " + w)
    types = {s["position"]: s.get("slide_type") for s in deck.get("slides", [])}
    for t in deck.get("topics", []):
        allp = [p for st in t.get("subtopics", []) for p in st.get("slide_positions", [])]
        print(f"{t['topic_id']:<12} p{compress_positions(allp) if allp else '-':<10} {t['title']}")
        for st in t.get("subtopics", []):
            ps = st.get("slide_positions", [])
            nsteps = sum(1 for x in ps if types.get(x) in ("build_step", "repeat"))
            print(f"  {st['subtopic_id']:<12} p{compress_positions(ps) if ps else '-':<10} {st['title']}"
                  + (f"  ({nsteps} build steps)" if nsteps else ""))
    return 0


def cmd_days(a) -> int:
    ci = course_index()
    if ci and ci.get("days_overview"):
        for d in ci["days_overview"]:
            print(f"Day {d['day']}: {d['title']} | {' '.join(d.get('deck_ids', []))} | {d.get('file', '')}")
            if d.get("one_line_summary"):
                print(f"  {d['one_line_summary']}")
        return 0
    seen = {}
    for d in decks_by_id().values():
        seen.setdefault(d["day"], []).append(d["deck_id"])
    for day, ids in seen.items():
        print(f"Day {day}: {' '.join(ids)}")
    return 0


def cmd_exam(a) -> int:
    ci = course_index()
    items = ci.get("exam_information", []) if ci else None
    if not items:
        recs = load_records()
        items = [{"slide_ref": r["id"], "statement": r.get("summary", "")} for r in recs.values() if r.get("exam_relevant")]
    if not items:
        print("no exam-relevant slides recorded")
        return 1
    recs = load_records() if SLIDES_JSONL.exists() else {}
    for x in items:
        src = recs.get(x["slide_ref"], {}).get("source", "")
        print(f"{x['slide_ref']}: {one_line(x['statement'])}" + (f"  -> {src}" if src else ""))
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles/pipes: do not crash on non-ASCII slide text
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("search", help="BM25 search over slides")
    p.add_argument("query")
    p.add_argument("--day", type=int)
    p.add_argument("--deck")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--type", choices=("all", "slide", "goal"), default="all", help="restrict hits (default all)")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("show", help="full record of one slide (resolves same_content_as)")
    p.add_argument("slide_id")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("equations", help="equation overview")
    p.add_argument("--name", help="substring of canonical_name")
    p.add_argument("--all", action="store_true", help="also list names that only occur as worked examples")
    p = sub.add_parser("concepts", help="concept overview")
    p.add_argument("name", nargs="?")
    p = sub.add_parser("deck", help="table of contents of a deck")
    p.add_argument("deck_id")
    sub.add_parser("days", help="one line per day")
    sub.add_parser("exam", help="exam/grading statements")
    p = sub.add_parser("goals", help="list the course learning goals")
    p.add_argument("--day", type=int)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("goal", help="one learning goal with its slides and practice prompts")
    p.add_argument("goal_id")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args()
    return {"search": cmd_search, "show": cmd_show, "equations": cmd_equations, "concepts": cmd_concepts,
            "deck": cmd_deck, "days": cmd_days, "exam": cmd_exam, "goals": cmd_goals, "goal": cmd_goal}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
