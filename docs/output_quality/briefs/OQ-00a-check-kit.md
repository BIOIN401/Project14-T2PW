# OQ-00a (Sonnet, high effort): the check kit

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Then `docs/output_quality/PLAN.md` sections 4, 5 and 8.
Worktree `C:/t/oq/OQ-00a`, branch `oq/OQ-00a-check-kit`. Scratch `C:/t/vis-runs/scratch/oq/OQ-00a/`.

## Why

Nothing today compares the drawing with the data, or the drawing with the SBML. Every other task in this track is
judged by what you build here. If the kit is wrong or blind, the whole night is unproven. Build it to be trusted.

## What to build

### 1. Checks, in the repo: `src/t2pw/vision/checks/output_checks.py`

Pure functions, no network, no LLM. Each returns a list of findings `{check, severity, where, detail}`.

1. **model_vs_drawing.** Every reaction, transport, interaction and participant of the payload the drawing was made
   from is drawn, or is on the drawing's own named hidden list. Every drawn node maps back to a payload entity.
   Reuse the parsing in `vision/diagram/selfcheck.py` and the node set of `diagram.drawing_geometry`; do not write a
   second SVG parser if one of those gives you the nodes.
2. **drawing_vs_sbml.** Same reactions. Same participants per reaction with the same role (substrate, product,
   catalyst, transporter, regulator). Same place for each participant. One drawn molecule in one place is one SBML
   species. Report every difference with both sides named.
3. **names.** Every displayed name is the paper's own name for the entity (`raw_name` when present, otherwise the
   extraction name) or a name or synonym carried by its mapped record. Today's biotin payload must fail this: an
   entity named "glycogen" has `raw_name` "biotin".
4. **invariants.**
   - no two entities of one kind share a verified identifier;
   - no two steps have the same participants on each side in the same place;
   - every transport joins two different places;
   - no molecule is produced in one place and consumed in another with no transport between them;
   - every place label is stated, database-backed or marked as a default;
   - SBML: libsbml reports 0 errors; counts of species and reactions without a layout glyph are 0.
5. **score(payload, reference).** Against `docs/output_quality/reference/<slug>.json` (task OQ-00b writes these; its
   brief defines the format, read it). Two tiers, reported separately:
   - paper-stated content: recall and count of wrong items for main participants, enzymes, transporters, places,
     regulation;
   - completion: per step, "equals reference", "not anchored" or "wrong", and the list of wrongly added participants;
   - anything on `must_not_appear` that appears.
   Match molecules by identifier first, then by the name and `aka` lists in the reference. If no reference file
   exists, skip the score and say so.

One test per check in `tests/test_oq_00a_output_checks.py`: a tiny hand-made payload that passes, and the same payload
with the defect injected that fails. A check with no failing test is not done.

### 2. The kit, outside the repo: `C:/t/vis-runs/oqkit/`

Model it on what already works: `C:/t/vis-runs/scratch/sm-d/final_b.sh` and `show.py` (how the delivered set was
made), `C:/t/vis-runs/v34kit/sbml_v34.py` (served SBML), `C:/t/vis-runs/kit/shoot.py` (PNG at device scale 2),
`C:/t/vis-runs/kit/redraw.sh` (queue usage).

    "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/oqkit/oq.sh <tree> <label> [<runs-file>]

- `<runs-file>` lists `slug<TAB>run_dir`; default is the four study runs in `RULES.md` section 4.
- For each pathway: load `final_mapped.json`; if `<tree>` has `t2pw.service.final_payload_stages`, apply
  `apply_output_stages` to it (task OQ-02 adds that module; import it defensively so the kit works before it lands);
  then produce through `t2pw.vision.generate` exactly what the server serves: the drawing in every style plus auto,
  and the SBML.
- Write `C:/t/vis-runs/out/oq/<label>/<slug>/`: `final_payload.json`, `<style>.svg`, `served.sbml`, `checks.json`,
  `score.json`, and `png/<slug>_<style>.png`.
- Write `C:/t/vis-runs/out/oq/<label>/summary.md`: one table, one row per pathway, one column per acceptance item of
  PLAN section 8, a number in each cell. And `HEAD.txt` with the tree, its SHA and `git status --porcelain`.
- `oq_compare.sh <labelA> <labelB>`: which checks changed state, which counts moved, side-by-side PNG pairs.
- The whole run is one queued heavy job (MINGB 4). A `README.md` in the kit says how to run it and what each output is.

## Done when

- The focused tests pass.
- Run on the unchanged code as label `oq-base`, the kit reports at least:
  - biotin: the "glycogen" name; duplicate steps; SBML species "dethibiotin" beside "dethiobiotin"; transports with
    no transporter;
  - irinotecan: drawing and SBML disagree on the place of the liver reactions; one drawn molecule is several SBML
    species;
  - urea cycle: duplicate steps; ornithine made in the cytosol and used in the mitochondrial matrix with no transport;
  - all four: zero stated stoichiometry.
  If it misses one of these, the check is wrong. Fix the check, not the list.
- Two runs of the kit on the same tree give byte-identical `checks.json`.

## Boundary

New files only: `src/t2pw/vision/checks/output_checks.py`, `tests/test_oq_00a_*.py`, everything under
`C:/t/vis-runs/oqkit/`. You may import anything; you change no existing source file. If a check needs a hook in the
renderer or the exporter to see something, report it as an open question rather than adding it.

## Not yours

Fixing any defect the kit finds. Writing the reference answers.
