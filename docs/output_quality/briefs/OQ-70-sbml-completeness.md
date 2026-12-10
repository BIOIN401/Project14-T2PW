# OQ-70 (Sonnet, high effort): the SBML says everything the drawing shows

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Finding F10 and decision D-OQ1 in
`docs/output_quality/PLAN.md`. Read the RESULT docs of OQ-20, OQ-40, OQ-41, OQ-42 and OQ-50 in
`docs/output_quality/results/`: they define the fields you export.
Worktree `C:/t/oq/OQ-70`, branch `oq/OQ-70-sbml-completeness`, cut after OQ-41 and OQ-50 are merged.
Scratch `C:/t/vis-runs/scratch/oq/OQ-70/`.

## Defect (verified in the four delivered SBML files)

- No `speciesReference` has a `stoichiometry`. Each file says so itself: `stoichiometryStated="0"`.
- Every reaction is `reversible="false"`, with `directionStated="0"`.
- No transport has a modifier, so no transporter is in the file.
- Regulation is only a `t2pw:interaction` annotation on the model (scout: `sbml.py` about 816-834). A reader that
  understands SBML but not our annotation sees no inhibitor or activator.

## Cause (confirm first)

`src/t2pw/clean_model/export/sbml.py`:

- Verified, `_spref` (about 673-680): a coefficient is written only when its field is labelled `paper`; otherwise
  the attribute is omitted and `t2pw:stoichiometry state="unstated"` is written.
- Verified, `_direction` (about 690-698): only a `paper`-labelled value counts.
- Scout: transporters become modifiers with SBO:0000013 (about 771-814); none arrive because the payload had none
  (OQ-10 and OQ-20 fix the supply).
- `src/t2pw/clean_model/model.py` labels a payload coefficient `default` or `inferred`, never `paper` or `db`
  (about 163-164, scout).

## Required behaviour

1. **Stoichiometry.** A coefficient from the paper (`stated_stoichiometry`, label `paper`) or from the reaction's
   `completion` (label `db`) is written as the `stoichiometry` attribute. An annotation beside it names the source:
   paper, or the Rhea accession. A coefficient with neither stays unwritten and "unstated", as now: never write a
   default 1. The model-level counts gain the number taken from a database next to the number stated.
2. **Database-added species** carry an annotation with the source and accession, so a consumer can filter them.
3. **Reversibility.** `reversible="true"` when the payload says the paper stated it (task OQ-30 adds the field).
   Otherwise as now.
4. **Regulation as modifiers.** A regulator of an enzyme is a `modifierSpeciesReference` on every reaction that
   enzyme catalyses, with SBO:0000020 (inhibitor) or SBO:0000459 (stimulator). A regulator of a reaction is a
   modifier on that reaction. The existing annotation stays. A link whose target takes part in no reaction (an
   operon) stays an annotation only, and its entities are not written as species with no reaction.
5. **Transporters** are modifiers on their transport with a transporter term, not the catalyst term. Scout: the
   code overwrites the term to SBO:0000013 (about line 799). Choose the correct SBO term and say which.
6. **Inferred transports** (OQ-42) are reactions with an annotation that says they were inferred and why.
7. **Not anchored, not stated.** A reaction with `completion.source == "none"` and a place that is a default or not
   stated say so in an annotation, matching what the drawing marks.
8. **Same content as the drawing.** One drawn molecule in one place is one species. Every reaction, participant,
   role and place the drawing shows is in the file, and nothing else is. `mentioned_not_placed` goes into a
   model-level annotation, not species.
9. **Layout and Render.** Every species and reaction has a glyph: the exporter's own `species_without_glyph` and
   `reactions_without_glyph` are 0 on the four study pathways. No compartment glyph for an empty compartment.
10. **Valid.** libsbml reports 0 errors. Warnings 80601 (no initial amount) and 80501 (no compartment size) are
    deliberate and stay; any other warning is listed with its cause.

## Check

- `tests/test_oq_70_*.py`: one test per numbered item on small hand-made payloads, reading the produced XML.
- Export the four study pathways from the replayed payloads
  (`C:/t/vis-runs/out/oq/<latest label>/<slug>/final_payload.json`). Report per pathway: species, reactions,
  compartments; coefficients from the paper, from a database, unstated; modifiers by role; libsbml errors and
  warnings by id.
- The kit's drawing-vs-SBML check: zero difference on all four. If the drawing and the SBML disagree and the
  drawing is the one that is wrong, report it to the orchestrator; OQ-60 owns the drawing.
- Tests that assert "stoichiometry is never written unless paper-labelled" or "regulation is annotation only" encode
  the old rule. Update only those assertions and list each one. The cross-format check in
  `src/t2pw/vision/checks/consistency.py` compares SBML with PWML, SBGN and KGML: database-added species will differ
  from PWML if PWML does not carry them. Find out, and report how the check should treat it; do not weaken it
  silently.

## Boundary

`src/t2pw/clean_model/export/sbml.py`, `src/t2pw/clean_model/export/sbml_layout.py`,
`src/t2pw/clean_model/export/sbo.py`, `src/t2pw/clean_model/model.py`, `src/t2pw/clean_model/builder.py` (carrying
the new fields and labels through only), `tests/test_oq_70_*.py`.
Task OQ-60 works on the renderer at the same time. Do not touch `vision/diagram/`.

## Not yours

KGML and SBGN exports. Anything in the payload: if a field you need is missing or wrong, report it.

## Addition of 2026-12-10 (from OQ-20 review 2)

- OQ-20 puts back actors with their Stage-1 provenance (biotin BioX, `provenance: "inferred"`). The SBML writes a
  `modifierSpeciesReference` with no label, while the species and reaction say `label="paper"`. Required: every
  modifier reference carries `t2pw:provenance label=<actor provenance>` (and the accession when `db`), so the SBML
  matches the drawing's mark. Test on biotin BioX.
