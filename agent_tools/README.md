# agent_tools: search the lecture slides and practise the learning goals

This folder holds searchable text versions of every BMLB lecture deck (Day 0 to Day 6) and the course
learning goals (`learning_goals.md`), each linked to the slides that teach it and with practice
questions plus answer outlines. Use it by hand, or let your own coding agent (Claude Code, Codex,
Copilot, ...) search it to answer your questions or quiz you.

The transcripts were made with AI help and checked, but they can contain mistakes. **The slides
themselves are the source of truth**: always open the PDF page a hit points to.

## Commands

Run from the course folder. The tool only needs Python 3 (no extra packages), so in the course
environment use:

```bash
uv run --no-sync python agent_tools/slides_search.py search "how do I choose k in k-means"   # search slides and goals
uv run --no-sync python agent_tools/slides_search.py search "backprop hidden layer" --day 3 -k 5
uv run --no-sync python agent_tools/slides_search.py show D4.1:s068          # one slide in full
uv run --no-sync python agent_tools/slides_search.py goals --day 4           # learning goals of a day
uv run --no-sync python agent_tools/slides_search.py goal LG-D4-L9-04        # one goal: its slides + practice questions
uv run --no-sync python agent_tools/slides_search.py equations --name sigmoid
uv run --no-sync python agent_tools/slides_search.py concepts "gradient descent"
uv run --no-sync python agent_tools/slides_search.py exam                    # what the slides say about the exam
rg -i "dendrogram" agent_tools/slide_transcripts/slides.jsonl                # exact words (or grep)
```

More: `deck D4.1` (table of contents of a deck), `days` (one line per day), `--type slide|goal` to
limit search hits, `--json` for machine-readable output.

## Reading the output

- Every hit ends with a pointer to the slide, e.g. `Day4/Presentation/Day4_1_...pdf#page=68`: the
  PDF file and the page number. Page numbers are PDF pages; the number printed on a slide can differ
  by a few.
- `ERRATA`: the slide probably contains an error (see `show` for what it is).
- `OUTDATED`: the slide comes from an older edition of the course (for example the 2024 project
  introduction); check the current instructions.
- `EXAM`: the slide says something about the exam or grading.
- `inferred_explanation` lines start with "Likely:": they guess what was said in the lecture and are
  not on the slide.

## Practising with your agent

Ask your agent, for example: "Use `agent_tools/slides_search.py` to quiz me on the Day 4 learning
goals. Run `goals --day 4`, then `goal <id>` for each goal, ask me the practice questions one at a
time, compare my answer with the answer outline and point me to the slide pages." Tell it to cite the
`pdf#page=N` pointers so you can check the slides yourself.

## What is in here

```
slides_search.py, slides_bm25.py, slides_common.py   the search tool
slide_transcripts/Day0.json .. Day6.json             all slides per day (text, images, equations)
slide_transcripts/slides.jsonl                       one slide per line, for grep/rg
slide_transcripts/learning_goals.json                learning goals + slide links + practice questions
slide_transcripts/course_index.json                  days, equations, concepts, exam statements
index/bm25_index.json                                search index
```
