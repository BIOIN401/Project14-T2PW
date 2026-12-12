# F2 (Sonnet, high effort): source and id counter (criteria A2 and A3)

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

This task is yours: take full ownership of it and be thorough. You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Plan source: `C:/t/vis-runs/status/PO-PLAN-2026-12-11.md`
(A2: unsourced element count is 0; A3: proteins to UniProt, small molecules to ChEBI, any no-id item visibly flagged)
and `C:/t/vis-runs/status/sub/F-sources-dispatch.md` row F2.
Worktree `C:/t/oq/F2`, branch `oq/F2-source-count`, cut from `oq/integration` @ `119e7c83`. Scratch `C:/t/vis-runs/scratch/oq/F2/`.

## Definitions

- **Element**: every species, reaction and compartment that the drawing or the SBML shows.
- **Source**: exactly one of (a) a database record, database name plus id; (b) a paper quote with its PMID (or the name of
  the user's uploaded file or pasted text), where the quote is really in that text; (c) a named rule from the written
  common-knowledge list. A model's own inference is NOT a source.
- **Tier**: 1 user input, 2 local data, 3 online curated database, 4 paper found by search, 5 named rule. Tier 6 is
  "nothing found": a visible open gap, never a guess.

## What to build

A READ-ONLY script that takes a finished run folder (the kit's per-pathway output folders under
`C:/t/vis-runs/out/oq/<label>/`, which hold the final payload, the SBML and the drawing SVG per pathway; confirm the layout
first) and writes ONE JSON file plus ONE readable table (markdown). Suggested home: `scripts/oq_source_count.py` or
under `src/t2pw/vision/checks/source_count.py` plus a thin CLI; choose, justify in the RESULT, and reuse the kit's readers
(`src/t2pw/vision/checks/`, `C:/t/vis-runs/oqkit/`) instead of writing new parsers for the payload, SBML or SVG.

Per pathway it reports:

1. elements by kind (species, reaction, compartment) and by tier;
2. unsourced elements, by name;
3. proteins with no UniProt id; small molecules with no ChEBI id;
4. for each item with no id: is it visibly flagged in the drawing, and is it flagged in the SBML (two separate answers).

Rules of the count:

- It reads the REAL outputs: the final payload, the SBML, the drawing SVG, not only the payload. An element that
  appears in the drawing or SBML but not in the payload counts as UNSOURCED (list it with where it was seen).
- It must NOT mark an element as sourced on the strength of a label alone. A source is sourced only if the record id (a
  database name plus a well-formed id) or the quote text with its source is actually present on the element, and, for a
  quote, the quote is found in its source text (use the verbatim matcher V8 has in `src/t2pw/vision/extend/literature.py`
  and what `src/t2pw/vision/checks/faithfulness.py` does; F1 is building a shared matcher in parallel on another
  branch, so call the existing one through one small adapter function that F1's matcher can replace later). A provenance
  label `paper`, `db`, `inferred`, `default` with nothing behind it is not a source. `inferred` and `default` with no
  record and no rule name are unsourced.
- Say how it decides what a "small molecule" and what a "protein" is (use the payload's own kind or entity type; do not
  guess from a name) and what "visibly flagged" means in the SVG (a marker, class or text the renderer emits for a
  no-id item; find what the renderer already emits and state it; if the renderer emits none, report that as a finding, it
  becomes F-work, and do not add one yourself since `vision/diagram/render.py` is another group's file).
- Exit code 0 always when it ran; the JSON has top-level totals and a `pass` field per criterion (A2: unsourced == 0; A3:
  no-id items all flagged) so that the OQ-82 report can read it.
- Output files go under the run folder's sibling `source_count/` or a path passed on the command line; the script
  never writes into the input folder.

## Then run it

Over the finished outputs in `C:/t/vis-runs/out/oq/oq-wA2` and give the BASELINE numbers: per pathway and total,
unsourced count, no-UniProt proteins, no-ChEBI molecules, flagged vs unflagged no-id items in the drawing and in the SBML,
tier mix. Commit the JSON and the table as `docs/output_quality/evidence/F2/baseline_oq-wA2.json` and `.md`. These numbers
decide how big F3 is. Report them in your very first message to the coordinator as soon as they exist, before the review
(send the numbers as the first lines of the final message). Spot-check by hand: pick 10 elements the script calls sourced
and 10 it calls unsourced across at least 3 pathways, and verify each against the raw payload yourself; list them in the
RESULT with what you found. A counter that has not been checked against the raw data is worth nothing.

## Boundary

The script file(s) named above (new), `tests/test_oq_F2_*.py`, `docs/output_quality/results/F2.md`,
`docs/output_quality/evidence/F2/`. No change to any existing source file. No pipeline run, no LLM, no network.

## Check

A focused test with a small synthetic run folder built in `tmp_path` that has one sourced element of each tier, one
element with a label but no record, one element in the SVG only, one protein without UniProt flagged and one not flagged,
and asserts the counts. Run through the queue per `briefs/TEST-RUN.md`. Fatal lint on the new `.py`. Commit code and
tests first (explicit pathspecs, `git commit -F` with a message file), then run the tests on the committed clean tree.
RESULT doc per RULES section 6.

Mechanics: never `python -`, `python -c` or a heredoc into python; scripts are files. Heavy jobs only through the queue,
waited for in the foreground with Monitor on the `finished:` line (not `BW_EXIT=95`); an agent that ends its turn while its
job waits kills the job. No LLM call. Never touch `.env`, caches, `smpdb`.
