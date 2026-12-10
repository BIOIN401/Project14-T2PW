# OQ-50 (Sonnet, high effort): one answer for identity and place, read by both outputs

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Findings F9 and F10 and design B in
`docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-50`, branch `oq/OQ-50-one-model`, cut after OQ-13 and OQ-20 are merged.
Scratch `C:/t/vis-runs/scratch/oq/OQ-50/`.

## Defect

The drawing and the SBML are made from the same payload and still disagree, because each works out identity and
place with its own rules.

| pathway | drawing | SBML |
|---|---|---|
| irinotecan | five liver reactions, their enzymes and products in "liver" | the same in "unspecified location"; APC in "blood"; M4 and NPC in "cell"; irinotecan is five species |
| artemisinin | whole pathway in "glandular trichomes" | precursors in "cell", two acids in "cell line", enzymes in "unspecified location" |
| biotin | each molecule once, correctly spelled | "dethibiotin" and "dethiobiotin" both present; main steps use the misspelled one |
| urea cycle | the cycle drawn twice, once in "cell - hepatocyte" and once in an untyped "cell" | twelve compartments, three of them empty |

Display names are a third disagreement with the paper: "Cocaine esterase" for the paper's CES2, "Hydrogen
carbonate" for bicarbonate, "Oxoglutaric acid" for alpha-ketoglutarate.

## Cause (confirm first)

- **Place of a step with no stated state.** Verified: `src/t2pw/vision/drawing_model.py`, function `state()`
  (about 284-306): nothing stated returns `default_bs`, the first state in the list. Scout:
  `src/t2pw/clean_model/export/sbml.py` `_one` (about 339-358) returns None, which becomes
  `c_unspecified_location`.
- **Place of a participant.** Scout: the drawing puts every participant in its step's box and never reads
  `element_locations` (`render.py` about 224-226, 320-321). The SBML uses `element_locations` and a pick order for
  a molecule with several placements (`sbml.py` `pick`, about 424-445; VIS-41).
- **Identity.** Scout: the drawing merges rows by a shared, non-conflicting ChEBI, KEGG or HMDB id and by exact
  synonym (`drawing_model.py` about 115-215; VIS-44). Verified: the SBML keys an entity on `(kind, _lkey(name))`
  (`sbml.py` about 244-260).
- **States.** Scout: `src/t2pw/service/final_payload_merge.py` `_state_groups` (about 322-446) merges states only
  when species, location, cell type and tissue all agree; a missing cell type on one side blocks the merge; a
  "cell" state with no cell type and no tissue never merges. Box identity in the renderer is
  `(location key, cell type key)` (`render.py` about 209), so an untyped state is always its own box.
- Both outputs already share the place-naming function `Registry.place` in `src/t2pw/vision/locations.py`. The
  difference is what they feed it.

## Required behaviour

### 1. One identity rule

One function decides which payload rows are the same entity. Move the drawing's rule (shared non-conflicting id,
exact synonym, never across kinds, never over conflicting ids) to a place both outputs import, and make the SBML
exporter use it. Two rows that are one entity are one SBML species per place. Keep every rule VIS-44 set; this task
shares the rule, it does not loosen it.

### 2. One display name

The name shown in the drawing and written as the SBML species name is the paper's own name for the entity:
`raw_name` when present, otherwise the extraction name. For merged rows, the spelling the mapped record confirms as a
name or synonym wins over a typo. The database's canonical name is kept for the hover text and the SBML annotation.
A protein the paper names by gene symbol shows the symbol.

### 3. One place rule

One function, used by both outputs, gives the place of a step and of each participant, with a basis label:

- **A reaction happens in one place.** All its participants and enzymes are in the step's place. A molecule's other
  recorded placements mean it is also found there; they do not move it out of the reaction. (The oxidation of
  irinotecan happens in the liver although the paper measured the product in plasma.)
- **The step's place** is, in order:
  1. its stated state (`stated`);
  2. the one place all its participants are otherwise known to be in, from transports' sides and
     `element_locations` (`shared`);
  3. `pathway_context.default_biological_state` when the payload has it (task OQ-30 adds it) (`pathway`);
  4. none: "location not stated", in both outputs, under the same name (`not_stated`).
- The drawing's "first state in the list" fallback and the SBML's separate "unspecified location" both go.
- **A transport's cargo** is in the from-place on one side and the to-place on the other, as now.
- **A defaulted "cell" is not a statement.** A subcellular location that is a default (the marker task OQ-12 adds,
  or on older saved runs a "cell" whose lineage stage is `audit_repair`) does not override a tissue or cell type and
  does not count as stated.

### 4. States that name one place are one state

A payload stage `resolve_states(payload, ctx)`, registered first in `final_payload_stages.STAGES`, extending the
existing state merge:

- a state with no stated fields whose name, with " state" removed, equals another state's name, tissue, cell type
  or location is that state;
- a state that lacks a cell type merges into the state with the same species and location that has one, **only when
  exactly one such state exists** in the payload. Label it as an inferred merge;
- every merge is reported with both names, and every reference is rewritten, following the pattern
  `merge_states_and_duplicates` already uses.

### 5. No empty places

The SBML holds no compartment with nothing in it, and the drawing draws no empty box.

## Check

- `tests/test_oq_50_*.py`: one test per numbered rule; one that builds the drawing model and the SBML from the same
  small payload and asserts the same entities, the same place for every participant, and the same names.
- Replay the four study runs with the kit. The gates are the kit's own: **drawing vs SBML: zero difference** on
  places and identity; the names check passes; no duplicate entities. Report the counts before and after per
  pathway.
- VIS-37 and VIS-41 tests (`tests/test_vis37_locations.py` and the VIS-41 tests) encode the old SBML placement.
  Where they assert a participant sits in its own single placement instead of its reaction's place, that is the old
  rule: update those assertions only and list each with old and new.
- The nine showcase pathways: no drawing worse on crossings, backward arrows, overlaps or selfcheck. Merged states
  should reduce boxes; report it.

## Boundary

`src/t2pw/vision/locations.py`, `src/t2pw/vision/drawing_model.py`, `src/t2pw/vision/diagram/render.py` (only
where it chooses a compartment or a label text), `src/t2pw/clean_model/builder.py`,
`src/t2pw/clean_model/export/sbml.py`, `src/t2pw/clean_model/export/sbml_layout.py`,
`src/t2pw/service/final_payload_merge.py` (states only; OQ-41 owns the reaction merge),
one registration line in `src/t2pw/service/final_payload_stages.py`, `tests/test_oq_50_*.py`.

## Not yours

New visual elements (OQ-60). SBML stoichiometry and modifiers (OQ-70).

## Added 2026-12-09 (product owner approved; binding like the rest of this brief)

Evidence for all three points: the live irinotecan run of 2026-12-09 on `oq/integration` @ `04f31ffc`,
`C:/t/vis-runs/show1209-out/legs/irinotecan/2026-12-09_1224/papers/PMC13246723/strict`, drawn in
`C:/t/vis-runs/out/oq/show-live-merged/irinotecan/` (kit `checks.json`: 20 `drawing_vs_sbml` errors). Add this run
to your replay check beside the four study runs.

### A. You are the reader of the pathway default place

Rule 3, step 3 names `pathway_context.default_biological_state`. Task OQ-30 writes that field, and its report says
no stage reads it today. This task is the reader. In the run above, Stage 1 gave all three reactions no state at
all; the drawing put them, their enzymes and their products in "blood" (the first state in the list) and the SBML
put them in "unspecified location": 12 of the 20 errors. The paper describes these steps as hepatic.

- Test both payload shapes: with the field (steps take the pathway place, basis `pathway`, in both outputs) and
  without it (steps are "location not stated" in both outputs, under one name). Never the first state in the list.
- A pathway default never overrides a stated state or a place shared by all participants (steps 1 and 2).
- Show the basis: a step placed by `pathway` or `not_stated` must be told apart from a stated one in the output
  model, so that OQ-60 and OQ-70 can mark it.

### B. One node per entity per place, whatever its roles

In the same picture Cytochrome P450 3A4, Cytochrome P450 3A5 and UDP-glucuronosyltransferase 1-1 are each drawn
twice in one place: once as the catalyst of a step and once as the target of an inhibition link. A reader takes
them for two proteins.

- An entity that catalyses a step and is also an endpoint of a regulation or interaction link is ONE node in that
  place; the link ends on the catalyst node. The same for a regulator that is also a substrate or product of the
  step it regulates (OQ-13 review 2, last nit: OQ-13 always makes a per-step copy of a regulator).
- A separate copy of a regulator is made only when the entity is not otherwise drawn in that place.
- The SBML follows: one species per entity per place, and the modifier reference points at it. The kit check
  `drawing_vs_sbml` must not report "drawn but has no SBML species" for an interaction endpoint: 6 of the 20
  errors above are of that kind; find out which entities they are and fix the cause, or report exactly why not.
- Boundary extended for this to the places in `render.py` that create a node for an interaction endpoint or a
  regulator (`add_regulators` and the interaction endpoint code near it).

### C. What counts as a default place (rulings of the OQ-12 review; read `docs/output_quality/results/OQ-12.md`,
section "For OQ-50, OQ-60, OQ-70", on the OQ-12 branch if it is not merged yet)

- A location is a default when the row field `subcellular_location_is_default` is true, OR the state name is
  exactly `__auto_state__`, OR (older saved runs) the location is "cell" and the lineage includes `audit_repair`.
  The run above has such a row: `__auto_state__` with location "cell".
- Never treat a state as a default because its name starts with `AutoState_`: the gap resolver creates
  database-grounded states with such names (the run above has two, for the endoplasmic reticulum). Do not reuse
  `final_payload_merge.is_placeholder` for this.
- The state merge (`final_payload_merge._merge_states`) and `final_payload_compartments` must treat a marked row
  like a placeholder; they do not today. The merge keys a state with no location by its name: re-check which
  tissue-only states merge once "cell" is no longer written on them.
- The marker means "not stated by the paper", not "the value is cell". The row field `place_from_state_name`
  (OQ-12) says a place was taken from the state name.
- Open nit carried from OQ-11: `_hmdb_variants` (`src/t2pw/pwml/name_index.py:36-46`) assumes an "HMDB" prefix.
  If your shared identity rule compares HMDB ids, handle an id without the prefix or report it.
