# OQ-43 (Sonnet): `Reaction.KEYS` gets `direction` and `reversible`

Read `docs/output_quality/RULES.md` first and follow it exactly. Worktree `C:/t/oq/OQ-43`, branch
`oq/OQ-43-reaction-keys`, cut from `oq/integration` @ `d2d7d4cc`. Scratch `C:/t/vis-runs/scratch/oq/OQ-43/`.
Source: OQ-41 RESULT sections 0 and 7 (branch `oq/OQ-41-consolidation`, read only), open question 6.

## Defect

`src/t2pw/clean_model/model.py`, class `Reaction`: the dataclass has the fields `direction` and `reversible`
(lines ~378-379) but `Reaction.KEYS` (line ~385) does not list them. `Node.from_raw` therefore puts both payload keys
into `extras` (verbatim, no provenance label) and leaves the fields absent. `export/sbml.py::_direction` (line ~689)
reads only `rx.reversible` and `rx.direction`, so it never sees them: every reaction is written `reversible="false"`
with the note "the paper did not state a direction".

It is invisible today because few payload rows carry the keys. Once `T2PW_CONSOLIDATION=1` (OQ-41) merges two
opposite-direction copies into one step with `direction "<>"` and `reversible true`, the drawing shows one reversible
step and the SBML says `reversible="false"`: drawing and SBML disagree (RULES section 2).

## Cause status

Verified by reading (OQ-41 reviewer and sub-orchestrator). You must reproduce it first: build a Reaction from a raw
dict with `"reversible": True` and `"direction": "<>"`, run the SBML export, and show `reversible="false"` today.
If the cause differs, stop and report.

## Change (keep the diff minimal; OQ-50 and OQ-70 also edit `clean_model`)

1. Add `"direction": "direction", "reversible": "reversible"` to `Reaction.KEYS`. Nothing else in `model.py`.
2. Decide the provenance label with evidence, not by guessing. `from_raw` labels a KEYS field with
   `entity_label(raw)` unless the key is in IDS, EVID, META or DEFAULTS. `_direction` counts a value as stated only
   when `_stated(f)` is true (read `_stated`). Check what label the stage-written `reversible`/`direction` get, and
   whether they must count as stated. A direction that came from the paper is stated; one the pipeline defaulted is not.
   If the existing label logic already does the right thing, add nothing else. If it does not, say what you found and
   stop for a ruling instead of inventing a rule.
3. Grep every reader of `rx.extras["reversible"]`, `extras.get("direction")`, `"reversible"` and `"direction"` across
   `src/` (builder, fill, exporters, vision, service). Any code that read the value from `extras` must still see it.
   `to_raw` writes KEYS first and extras last: check that a round trip keeps the same keys and values (key order may
   change; say whether any test or output compares order).
4. Test: new file `tests/test_oq_43_reaction_keys.py`. It must FAIL without the fix and pass with it (prove both: run
   it once on the base `d2d7d4cc` source and once on your head, keep both logs). Cover: from_raw/to_raw round trip
   keeps `reversible` and `direction`; SBML of a reaction with a stated reversible `true` writes `reversible="true"`
   and `t2pw:directionStated` true; a reaction with neither key is unchanged (`false`, not stated); an explicit
   `reversible false` from the payload.
5. Existing tests: `tests/test_clean_model_model.py`, `tests/test_clean_model_sbml.py`, `tests/test_clean_model_builder.py`
   must pass unchanged. If one needs an edit, stop and list old and new assertion in the RESULT doc.

## Boundary

`src/t2pw/clean_model/model.py` (the two KEYS names, plus whatever item 2 proves necessary),
`tests/test_oq_43_reaction_keys.py`, `docs/output_quality/**` for this task. No change to `export/sbml.py` unless
item 2 proves the label logic makes the fix a no-op; then stop and report first.

## Done when

- The new test fails on `d2d7d4cc` source and passes on the head.
- Focused set: the new file plus `tests/test_clean_model_model.py`, `tests/test_clean_model_sbml.py`,
  `tests/test_clean_model_builder.py`, `tests/test_sbml_layout.py`, `tests/test_sbml_render_pathwhiz_like.py`.
- Suite (`C:/t/vis-runs/suite2.sh <tree> <runid>`) shows the expected counts (SMOKE 511, golden 2, 8, 4, 24,
  equivalence 8, 14, 6, plus the printed vision and web chunks).
- One real check: take `final_payload.json` of the OQ-41 kit-on run for biotin or urea
  (`C:/t/vis-runs/out/oq/oqkit-oq41-kit2-on` or the newest oq41 label there) and show that a step that carries
  `reversible: true` is written `reversible="true"` by the SBML export of your head and `"false"` on base.
- RESULT doc `docs/output_quality/results/OQ-43.md` (what was wrong, change, before/after, what failed, open
  questions, edited tests), evidence under `docs/output_quality/evidence/OQ-43/`.

Commit code and tests in one commit FIRST, then run the tests on the committed clean tree; docs in a second commit.
