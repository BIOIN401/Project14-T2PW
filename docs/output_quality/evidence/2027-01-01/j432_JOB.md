# Job 432: how connected are the saved pathways once place counts? Count only

You can do this well: it is a careful count on files that already exist, and the answer picks the next job.

Scratch `C:/t/slimfetch/j432/` (script, outputs, `RESULT.md`). No worktree, no branch, no commit. Read-only on slim code: the code of the
runs is `C:/t/frz-7803b/slim` (never edit or move that tree). No pipeline change, no new pathway run, no model call, no OpenRouter, no KEGG,
no web request. The script runs on saved files only.

## Question (NOW.md: connected; job 209 did the same count on older code, NOW.md row 60; ERRORS A205)
The page and its "one piece" mark use `_Route.pieces()` in `t2pw_slim/out/describe.py`, which ignores place. The SBML (`t2pw_slim/out/sbml.py`)
writes one species per molecule per place. So a pathway can read "Its steps are all joined" on the page and be split in the file. How often,
and is the rest of the splitting about place or about missing reactions?

Saved case that shows the fault: find one in the data (page says "all joined", SBML split) and name it at the top of RESULT.md before the
totals. If none exists in any of the four runs, say so: that is itself an answer to item 3.

## Runs (all made on C:/t/frz-7803b; read `C:/t/r4/out/<run>/runs/<row>/`)
- `gemma@b1`, `gemma@b2`: old 30 rows (401..525). Row 401 has no pathway.sbml or description.md in b1/b2: list it as "no SBML", do not count it.
- `gemma@w1`, `gemma@w2`: new 30 rows (526..555). The 7 repeat rows are 526, 527, 529, 535, 537, 546, 554: report them apart from the clean 23.
Each run on its own. Never average runs or add old and new together.

## What to count, per row (write a csv per run, and totals per run into RESULT.md as they come)
Step set for both counts, so they compare: the steps pieces() uses, i.e. `shown(r)` and `_solid(r)` (status not "possible", scope not
"neighbour"), minus idle steps (`_Route.idle`). Join molecules: `_Text.link()` on each side, so cofactors, carriers and currency are ignored
the same way in both counts. Import these from the frozen tree (PYTHONPATH=C:/t/frz-7803b/slim); do not copy the rules.
1. `mol`: pieces by molecule, exactly as `_Route(t, core).pieces()` gives today. Call it, do not re-implement it.
2. `sbml`: pieces by molecule plus place. A node is (molecule, place) with place mapped the way `sbml.py`'s `home()` maps it (PART_OF rule:
   a compound in a part of an organelle shares the organelle's species when it is also used there and is not a cargo between the two).
   Unplaced is its own place (`not_stated`). Solid transports (status not "possible") join (cargo, from) with (cargo, to). Build it from
   pathway.json, then check it against the run's own pathway.sbml: parse the SBML (libsbml, or xml) and confirm each counted step's
   link molecules map to the species ids and compartments the SBML wrote. Report the number of rows where the two agree and show every
   disagreement. If `home()` is a closure you cannot import, restate it in 3 lines and say so.
3. `page_joined`: does description.md say "Its steps are all joined"? Flag rows where it does and `sbml` > 1.
4. `solid_placed`, `solid_unplaced`: solid core steps with a place, without one.

## Causes: every break gets one cause
Breaks in a row = `sbml - 1`. Split them into two layers so no order of causes can move a break from one layer to the other:
- Place breaks = `sbml - mol`. Each gets one of: (a) a step or run of steps with no place; (b) a membrane beside its compartment;
  (c) two real places and no transport; (d) a transport that is there but dashed (status "possible"). Attribute by union-find over the
  shared molecules that the place count does not join, taking (d), then (b), then (a), then (c); each union that lowers the piece count
  takes that cause. State the membrane-to-compartment table you use (a literal list of place keys seen in these runs) in RESULT.md.
- Molecule breaks = `mol - 1`. Each gets one of: (e) a dashed step (status "possible", shown) would join the two pieces; (f) one compound
  under two names (two compound ids with the same name after lower case and stripping charge/stereo marks, or a shared ChEBI/KEGG/InChIKey);
  (h) other (say what: a neighbour step, a join only through a carrier or currency molecule, an idle step); (g) no step found at all
  (nothing in the file joins them). Order: (e), (f), (h), then the rest is (g).
Counts per cause per run, old 30, clean 23 and 7 repeats apart. List the rows in (h) with one line each.

## Two what-ifs (copies of the data in memory, nothing written into slim/ or into the runs)
- A: an unplaced core step takes the place its placed neighbours (steps sharing a link molecule, after `home()`) all agree on; repeat until
  nothing changes. Pieces left. A join is "supported" only if the place given is among that step's own `recorded_places`; count joins
  made with no such support.
- B: a step placed in a membrane has its molecules written in the space beside the membrane (from your table; where two spaces border it,
  the one its neighbours use, else none). Pieces left. A join is "supported" only if a record in the file names that space for the step
  (`recorded_places` or `place_from`); count unsupported joins.
Both are upper bounds, not results: say so beside the numbers. Each what-if on its own and then both together.

## The answer this job feeds (do not build anything)
Totals per run: place breaks vs molecule breaks. If place breaks are most, the next job is storing the enzyme's place apart from its
molecules' places. If molecule breaks (missing reactions) are most, the next job is one more search after the last rule that dashes steps.
Write which one the counts support in each of the four runs, and by how much (counts and share). If the runs disagree, say so; no average.
"Most" means more than half of all breaks in that run. This mark is fixed now and is not changed after the result is seen.

## Check yourself
Hand-check three rows before you report: one where `sbml` == `mol` == 1, one where `sbml` > `mol`, one with a molecule break. For each,
write in RESULT.md the pieces you see by reading pathway.sbml directly.

## Limits
- No test run is needed (no slim change). Run the script through `docs/pwml_recovery_sprint/evidence/bounded_run.py` (in the main checkout
  `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW`) with `--cwd C:/t/slimfetch/j432`, PYTHONPATH=C:/t/frz-7803b/slim, a timeout, zero
  survivors. Python: `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim/.venv/Scripts/python.exe`. Script as a file (Write tool), never
  `python -` or a heredoc into python. No `&`. Kill only your own PIDs.
- Script under 400 lines. No pathway, compound, reaction or row id in the script's rules.
- Never open or print `.env`. Plain short sentences in RESULT.md, no em dashes, no quoted paper text.
- Write RESULT.md as you go: answer first, then per-run totals, causes, what-ifs, the check rows, the SBML agreement, what was not done.
