# OQ-72 (Sonnet, high effort): arrowheads match the stated direction; Rhea ids reach the SBML

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find
every little issue compounding in our code that everyone else has missed.

This task is yours: take full ownership of it and be thorough. You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Worktree `C:/t/oq/OQ-72`, branch
`oq/OQ-72-arrowheads`, cut from `oq/train-1` @ `7333dfc6`. Scratch `C:/t/vis-runs/scratch/oq/OQ-72/`.
Write your result also to `C:/t/vis-runs/scratch/oq/OQ-72/worker-report.md`; final message under 15 lines.

## Part A: arrowheads (render.py)

Reported defect (from a reading of the code, NOT yet confirmed by rendering):
- `render.py` around line 3229 (markers) and 2985-3005 (edge markers): `<marker id="arrs">` is `orient="auto-start-reverse"`
  AND its path is drawn pointing left (`M10,0 L0,5 L10,10`), so the arrowhead at the substrate end is flipped twice.
  A two-way step (`<>`, `rev=True` on the "sub" edge, `marker-start="url(#arrs)"`) therefore looks like a one-way step,
  and a `<` step (prod edge `nofwd`, no end marker; sub edge only has `arrs`) shows no usable arrowhead.
- A reviewer-tested fix was: path `M0,0 L10,5 L0,10 z`, `refX="9"` for `arrs`. Verify, do not trust.
- The legend glyph at ~3403 (`kind in ("rev","back")`) uses the same marker; check it.
- Steps: `drawing_model.py` ~427-434 sets `direction` (`>`, `<`, `<>`), `render.py` ~407-416 sets `rev` and `nofwd`.

Do first: **confirm by rendering, not by reading attributes.** Make a small payload (or take a real one from the study
pathways under `C:/t/vis-runs/new1203-out/legs/...`, and edit a copy's `direction`/`reversible` fields) with one `>`
step, one `<>` step and one `<` step, render it, rasterise the SVG to PNG (an existing helper or the browser path used by
`docs/output_quality/evidence/OQ-61/scripts/shoot1.py`; look for one before writing one), and LOOK at the PNGs
(Read tool on the image). Report what each step actually shows, before and after.

Required:
1. `>`: arrowhead at the product end only. `<>`: one at each end, both pointing outward. `<`: one at the substrate end
   only, pointing at the substrate, none at the product end. All drawing styles (auto, bands, spine, ring, any other
   style that draws steps; grep for every place a step edge is emitted and for every marker use).
2. The self-check (`diagram/selfcheck.py`, also `vision/checks/output_checks.py`) is blind to this because it reads
   attributes. Make it see this too: for each reaction it must derive from the drawing what arrowheads the drawn
   edges actually carry (marker plus the marker's real geometry/orientation as rendered, i.e. the tip direction,
   not just the attribute name) and compare with the step's stated direction (`data-` attributes on the step, or
   the model); report a failure when they disagree. A test must show it fails on the old marker and passes on the new.
3. **The other half: direction and reversibility in the SBML must say the same as the drawing.** Read
   `src/t2pw/clean_model/export/sbml.py` (`_direction` ~837, reaction export ~940-1000, transports ~1046) and the
   drawing's `direction`. For `>`, `<>`, `<` and unstated: what does the SBML say (`reversible`, reactant/product
   order, `t2pw:directionStated`, any note)? They must agree with the drawing for every case. SBML has no "stated
   backward"; decide the least invasive faithful form (for example keep substrate/product order and write a labelled
   `t2pw:direction` annotation, or swap the roles) and state which and why. Do not change what a paper-stated direction
   means in the model. If a change of meaning is needed, stop and write it as an open question.
   Add a check that fails when drawing and SBML disagree on a step's direction (the kit's `model_vs_drawing` checks
   may be the place; reuse).

## Part B: the Rhea ids of anchored reactions

Verified by group F: none of the 18 Rhea ids in the payload (`oq-wA2` run, `C:/t/vis-runs/out/oq/oq-wA2/`) reach the SBML
file. `sbml.py` has a `("reaction","rhea_id") -> rhea` MIRIAM mapping (~147, 170) and `_completion_els` writes a
`t2pw:completion` element with the accession, but no `bqbiol:is` / `identifiers.org/rhea/<digits>` reaches the reaction's
annotation. Confirm where the id is lost (field name? `extras.completion` only?), then write it as a MIRIAM annotation
on the reaction (`<bqbiol:is rdf:resource="https://identifiers.org/rhea/<digits>"/>` in the RDF annotation, the way
other reaction ids are written), for every anchored reaction (`completion.source` rhea or rhea_generic with a
`rhea_id`), and the transports too if they are anchored. Count: the four `oq-wA2` served.sbml must show 18 reactions with
the rhea annotation after re-export (re-export offline from the saved payloads; no LLM, no DB write). The drawing must not
change. libsbml: 0 errors.

## Boundary and rules

Files: `src/t2pw/vision/diagram/render.py`, `.../selfcheck.py`, `src/t2pw/vision/checks/output_checks.py`,
`src/t2pw/clean_model/export/sbml.py` (and `drawing_model.py` only if the cause is there), new tests
`tests/test_oq_72_*.py`, `docs/output_quality/results/OQ-72.md`, evidence under `docs/output_quality/evidence/OQ-72/`.
No biology changes. Golden-seam files untouched. No existing test edited unless its assertion contradicts the new
marker geometry; list any such edit with old and new assertion.

**Commit code and tests first, then run the tests on the committed clean tree.** Tests only through the queue, as a
script file (`docs/output_quality/briefs/TEST-RUN.md`, `C:/t/vis-runs/suite2.sh` for the exact wrapper lines), never
`python -`, `python -c` or a heredoc into python. Lock rule: the OQ-70 train run goes first; do not queue anything while
`C:/t/vis-runs/scratch/oq/train/chainT2.out` lacks `CHAIN_DONE`. Until then write and commit code, tests and RESULT,
run only single quick renders (bounded_run, no heavy lock, one at a time), and report "tests not yet run" plainly.
Quick offline direct calls of the new tests' logic are fine for a first signal; they do not replace the queued run.
A background job that you end your turn on is killed: wait in the foreground (Monitor) for `finished:`.

RESULT doc: what was wrong with the PNGs you looked at (before/after), what changed and why there, the SBML direction
table (drawing vs SBML for each case), the 18-id count per pathway, what you tried that failed, open questions, tests
edited. Final message: head SHA, files changed, the PNG paths, counts.
