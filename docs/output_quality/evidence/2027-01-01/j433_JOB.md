# Job 433: two location rules for molecules, scored against today. Code on branches, not merged

You can do this well: the rule is small, the data is saved, and a clean count decides it.

Worktree `C:/t/slimfetch/wt423` (reused; do not create another). Branches: `slim/fetch-j433` (the shared part, from slim/loop 0b782392),
then `slim/fetch-j433a` and `slim/fetch-j433b`, each one commit on top of it. Scratch `C:/t/slimfetch/j433/` (scripts, rewritten outputs,
`RESULT.md`). Nothing is merged and nothing goes on slim/loop. Push the three branches (never main, never force). No model call, no
OpenRouter, no KEGG, no web request.

## Question (NOW.md: connected; job 432 answer: most breaks are about place)
Job 432 (docs/output_quality/evidence/2027-01-01/j432_RESULT.md, j432_VERDICT.md) found 70% to 88% of SBML breaks are about place, most
from steps with no place, and the page's pieces() ignores place. Which rule for where a step's molecules are written joins the file
without making places up, and what does it cost in place detail?
Saved case: gemma@w1 row 534 (Calcidiol written in er_membrane and in mitochondrion, no transport) and gemma@w1 row 531 (two ER steps whose
products go on in "not stated"). Page says "all joined" for both; SBML has 2 and 3 pieces. Settles as "no" for a version if its SBML
pieces do not fall in all four runs, or any of the last four marks below fails.

## The two rules (a step and its enzyme always keep their place as today; transports keep their places as today)
- **A**: a molecule of a step is written in the step's place only when that place comes from the paper (`place` set, `place_inferred`
  False, no `place_from`) or from a Reactome or Plant Reactome record's own molecules (`place_from` names Reactome or Plant Reactome and does
  not end in "(the enzyme's place)"). Any other place (UniProt, GO, "(the enzyme's place)", "the steps next to it", "the one step next to
  it", an older inferred place with no `place_from`) leaves the step's molecules in "not stated". The enzyme stays in the step's place.
  Read `lookup/reactome.py` (lines about 250 to 262 and 333), `lookup/db_place.py` and `build/place_infer.py` for the exact `place_from`
  strings; match them by their general form, never by an id.
- **B**: places as today, but "not stated" is no longer a location of its own for a molecule. If a step with no place uses a molecule that
  the placed steps (and transport ends) have in exactly one place (after the PART_OF `home()` rule), that molecule points to that same
  species, and the step carries a note that its own place is not stated. Two or more places, or none: it stays "not stated".
  If steps with no place then join two different real places, that is an **unresolved crossing**: report it, and count it as a break.
  Definition for the count: pieces with crossings = pieces of the SBML graph when an unplaced step may join nodes of one real place
  only (its links into a second real place are cut). Crossings = that number minus the plain SBML pieces. Judge it on the link
  molecules only (as pieces() links: `_Text.link`).
PART_OF / `home()` in `out/sbml.py` stays as it is in both versions, applied after the rule.

## Code (small and general)
1. Shared commit on `slim/fetch-j433`: move the one decision "where is molecule X of step S written" (today's `home()` included) into
   one small new module in `t2pw_slim/out/` (pick a free name), used by `out/sbml.py`, by `out/drawing.py` and by `out/describe.py`.
   Behaviour today must not change in this commit: rewriting the four runs with it gives byte-identical pathway.sbml to slim/loop's
   rewrite. Prove it.
   - Drawing: today the renderer (`vendor/diagram/render.py`) draws every participant in its step's `biological_state_key`. Give each
     left/right participant its own `biological_state_key` from the shared rule in `drawing.py`, and let the renderer read it where it
     makes participant nodes (falling back to the step's key). If that needs more than about 30 changed lines in render.py, stop and
     report before going on.
   - describe.py: `_Route.pieces()` and the "Its steps are all joined" sentence count what the SBML has (molecule plus written place,
     solid transports join; in B, crossings count as breaks). describe.py is at 399 lines: net lines there must not grow past 400.
2. Commit on `slim/fetch-j433a`: rule A in the shared module only. Commit on `slim/fetch-j433b`: rule B in the shared module only (plus
   the one SBML note line for a pointed molecule, and its drawing hover note if one is cheap).
No pathway, compound, reaction, EC or row id anywhere. No file over 400 lines. No mocks. Unit tests: pure functions on literal inputs for
the shared rule (today, A, B, a crossing), in `tests/unit/`. Run all unit tests on each branch (CLAUDE.md command, `PYTHONPATH` and `--cwd`
on wt423, `--basetemp` with its parent made first); report counts per branch.

## Scoring: rewrite outputs from the saved pathway.json, no model call
Runs `C:/t/r4/out/gemma@b1`, `b2` (old 30, rows 401..525; row 401 has no outputs: list it, do not count it), `gemma@w1`, `w2` (new 30, rows
526..555; the 7 repeat rows 526, 527, 529, 535, 537, 546, 554 apart from the clean 23). Copy each row's pathway.json into
`C:/t/slimfetch/j433/out/<version>/<run>/<row>/` and call `run.write_outputs(Pathway.load(...), that_dir)` for three versions: today
(slim/loop code), A, B. Never write into `C:/t/r4`. First prove the "today" rewrite matches the saved pathway.sbml of each row (say how many
rows match byte for byte; explain any that do not). Check draw() and write_description() make no network request (read the code; say so).
One script file, run through `docs/pwml_recovery_sprint/evidence/bounded_run.py` with `--cwd` and PYTHONPATH on the tree of the version
being run (check out each branch in wt423 in turn, never two at once), zero survivors.

Per run (never averaged; old 30, clean 23 and 7 repeats apart), for today, A and B, into RESULT.md as they come, plus a csv per row:
1. SBML pieces with crossings counted as breaks (sum over rows), read from the written pathway.sbml with job 432's method
   (`C:/t/slimfetch/j432/count432.py`; reuse it, do not rewrite it).
2. Crossings alone.
3. Share of main molecules with a place: over (solid core step, link molecule) pairs, the share written in a real compartment in the SBML.
   And share of solid core steps with a place.
4. Solid steps gained or lost against today (by step id and by SBML reaction id).
5. Rows where the page (description.md) says "all joined" but the SBML has more than one piece.
6. Rows where the SBML and the drawing disagree: for the link molecules of solid core steps, the set of (molecule, place) in the SBML vs the
   set of (molecule, compartment) nodes the renderer builds (read its node model, not the SVG text). Show every disagreement.
7. SBML validity: problems `write_sbml` returns, per row.

## Pass marks (fixed now, not changed after a result is seen)
For each version on its own: (1) SBML pieces with crossings fall in all four runs against today; (2) 0 solid steps lost; (3) 0 rows where
the page says joined and the SBML splits; (4) 0 rows where SBML and drawing disagree; (5) 0 invalid SBML files; (6) the share of molecules
with a place does not fall. A may fail (6): report by how much per run.

## Drawings
Save before (today), A and B `pathway.svg` (and overview.svg if written) for three rows that split today: w1 534 (two real places, no
transport), w1 531 (no place), and one old-set row of your choice that splits today, into `C:/t/slimfetch/j433/drawings/`. Look at each and
say in one line what changed.

## RESULT.md
Answer first (which version passes which marks, per run), then per-run tables for today, A, B, crossings listed by row, the cost in place
detail (molecules that lose a place in A; molecules that gain one in B and from which step), the breaks left by cause (job 432's causes),
lines added and removed per branch (`t2pw_slim/` and `tests/` apart), unit test counts per branch, what was not done.

## Limits
Safety rules of CLAUDE.md: everything through bounded_run.py, no `&`, no `python -`, no heredoc into python, scripts as files (Write tool),
kill only your own PIDs, never open or print `.env`, stage files by name, `git commit -F <file>`, never `git commit -a`, never commit data/,
out/, outputs/, tmp/. Plain short sentences in RESULT.md, no em dashes, no quoted paper text. Do not review your own work.
