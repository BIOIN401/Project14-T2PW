```
VERDICT: CHANGES
Reviewed: oq/F5-no-id-flag 7333dfc6..2babf3ff (code 4e8dec85)
```

Two blocking findings, both small: a grouping rule (fix tried in scratch) and one existing test that this branch turns red. Everything the target asks for holds on the real payloads as they are today.
Finding 1 is the half of review 1 finding 2 that was not done (`merged_by_id`), plus a new miss the round-2 grouping brought in.

## Measured (my own script, not the worker's counters)

| payloads | flagged, drawing | flagged, SBML | false flags per node / per species | drawing and SBML flags differ |
|---|---|---|---|---|
| four oq-wA2 | 23 of 23 nodes (biotin 3, irinotecan 1, urea_cycle 13, artemisinin 6) | the same 23; 36 species elements (one per place) | 0 / 0 | 0 |
| nine older | 77 nodes | 98 species elements | 0 / 0 (UMP is flagged on purpose, see below) | 0 |
| 55 distinct run payloads under `C:/t/vis-runs/out` (no drawing: model and SBML) | 317 | 472 | 0 / 0 (UMP again) | 0 |

PWML, base 7333dfc6 against head, 7 pathways: irinotecan, urea_cycle, artemisinin, menaquinone, lipid-a, coenzyme-a byte-identical. biotin is refused with the same
message on both (PWML_IR_DUPLICATE_NAMED_ROW, not from this branch).

## Findings (most severe first)

1. **[blocking] src/t2pw/vision/generate.py:271-292 (`_mark_no_database_id`)**: the grouping is a second, different copy of the drawing's merge rule. Its docstring says
   "the drawing draws them as one node". That is not true in three cases, so a protein or molecule without an id loses its flag in BOTH outputs, or a node gets a false one.
   - **Proteins.** The drawing never merges proteins by synonym (drawing_model.py: "Compounds only"). The branch lets one protein's UniProt id clear the flag of another.
     Failure on a real payload (`vis34-selftest/leg-noir`, menaquinone): MenG lists `menH` as a synonym; they are two enzymes (P49016 and Q9CHK1), two nodes, two species.
     Take the UniProt id off MenH: 2 nodes with no mark, 1 species with no UniProt id and no `t2pw:noDatabaseId`. The same the other way round (MenG: 4 nodes, 1 species).
     Such ties are common: 6 protein pairs in the saved runs, 2 of them different enzymes (MenG/MenH, CES1/CES2). In the saved runs both of each pair happen to have an
     id, so no count shows it. Round 1 did not have this miss.
   - **Compounds that the drawing keeps apart.** The drawing refuses a synonym merge when the ChEBI, KEGG or HMDB ids conflict, and merges pairs only. The branch checks neither.
     Synthetic: `C` (KEGG C00022, synonym `Cc`) and `Cc` (KEGG C00033, ChEBI): two nodes, `C` has no ChEBI and no mark, in both outputs.
   - **Compounds that the drawing merges by a shared id** (`merged_by_id`, named in review 1's fix). Synthetic: `C` (KEGG C00022, no ChEBI) and `Cc` (KEGG C00022, CHEBI:15361) are one node;
     it wears "!" although the molecule has its ChEBI. The RESULT doc does not say this case was left out. No real case in 55 payloads (2 id merges, ids on both rows).

   Fix: delete the union-find and take the groups from `drawing_model.from_payload(p, "")[1]`: `merged_named_rows` (kept, folded), `merged_by_id` and `merged_by_synonym` (kept_pointer, merged_pointer).
   Flag a row when no row of its group passes `_has_id`. Less code, and it cannot drift from the drawing. I tried it in scratch (`fixprobe.py`): the three cases come out right, MenG and MenH
   are flagged, and every count on the four and on the 55 payloads stays exactly as in the table.
   Tests to add: a protein pair tied by a synonym (the one without the id IS flagged); a same-KEGG compound pair, first row without ChEBI (not flagged); a synonym pair with different KEGG ids (flagged).

2. **[blocking] tests/test_vision_diagram.py:57 (`test_reaction_transport_fixture_counts_and_pin`) fails on this branch.** The pinned sha256 of the fixture drawing is `0bfd3752...`; the branch gives
   `352cb46b110077cf5a166626fb5088a11b8b6b5afd33a4b457383ecd98c53b51`. Base 7333dfc6 gives the pinned value. I diffed the two drawings: the only difference is the two new `.mark.noid` lines of `diagram.css`, which
   every drawing embeds. So the drawing itself did not move and a new pin is right. The worker's test list left this file out, so "113 passed" did not show it, and the RESULT doc does not mention it.
   Fix: set the new pin with a comment (OQ-F5: two CSS lines), list old and new value in the RESULT doc, and add `test_vision_diagram.py` to the focused list.

3. **[should-fix] generate.py:244-246 and the comment in the test, "known gap"**: a row with its id only in `mapped_ids` gets no identifier in the SBML and no flag either. 0 rows in 55 payloads. Documented honestly; acceptable
   for this task. The right end is the SBML reading `mapped_ids`, not the flag.

4. **[nit] render.py:144**: the code comment still says "no database record identifies it". The text is gone from every output.

5. **[nit] UMP (lipid-a)**: "no ChEBI id in the data" is not quite true: the data has 17277, refused as another compound's id. Flagging it is right. Both outputs now agree.

6. **[nit] urea_cycle `Pi`**: "!" covers the top 2 px of the label on 3 nodes. Still readable. The only overlap on 13 drawings (measured in the browser).

## Review 1 findings, checked in code and on data
- 1 undeclared alias: **fixed** (`_Exporter._no_id`). biotin `dethibiotin` has no flag; its typo neighbour `7-keto-8-aminopelarogonic acid`, alias of a row without ChEBI, has one. Both match the drawing.
- 2 merged rows: **fixed for same-name rows (both orders) and for synonym pairs; not for `merged_by_id`; proteins broken the other way** (finding 1).
- 3 wording: **fixed** in the hover, the legend and the SBML text. They say only what was tested.
- 4 UMP / refused ChEBI: **fixed**, flagged in both. 5 `n/a`, `Unknown`, DrugBank only: **fixed**. 8 whitespace: **fixed**.

## The worker's open point: DMK and the other synonym pairs
**Yes, it is an A6 failure, and no, it is not F5's to fix.** One molecule is one node in the drawing and two species in the SBML. The base tree does the same; F5 neither causes nor worsens it. What it does:
- menaquinone: the SBML has `DMK` (no id) on the named MenA / MenG steps and `demethylmenaquinone` (CHEBI:48455) on "MenA reaction" / "MenG reaction"; the drawing shows one node.
- biotin, a study target: `dethibiotin` / `dethiobiotin` and the two spellings of 7-keto-8-aminopelargonic acid. The named steps (BioF, BioA, BioD, BioB) all use the two alias species, the id-bearing ones sit
  on the duplicate steps. An SBML reader finds the ChEBI id of dethiobiotin on the wrong copy of the chain.
- lipid-a (`2,3-diacylglucosamine` / `...-1-phosphate`) and ceramide (`serine` / `L-serine`, merged by id): the same split.

**Flagging per row is the smaller diff and the wrong answer.** The data does hold CHEBI:48455 for DMK, so "no ChEBI id in the data" would be a false flag, and the SBML would then disagree with the drawing on
the flag too. Keep F5's per-molecule decision. **Merging is the correct answer**, as its own A6 task, with two parts: (a) `_Exporter.entity()` resolves a name that only a declared row's synonym carries to that
row (as the drawing's `resolve` does) instead of creating an undeclared species: fixes biotin; (b) rows in the drawing's `merged_by_id` / `merged_by_synonym` become one species that carries the ids of all its rows: fixes
menaquinone, lipid-a, ceramide. Doing (b) once on the kept payload (rename through `payload.refs(..., rename=)`, as `_single_proteins` does) serves both outputs and would make finding 1's groups trivial.
It changes species counts, so it needs its own before/after. Until then 1 species of the study set (biotin `dethibiotin`) and 2 of the nine (`DMK`, `2,3-diacylglucosamine-1-phosphate`) have neither id nor flag.

## Boundary
Both files outside `vision/` are needed; recommend the orchestrator accepts them.
- `clean_model/builder.py` (1 line): the only place a payload row's field becomes a model flag, and it skipped compounds. Without it no molecule is flagged in the SBML. No reader tests a compound's flags for truth, only for named values.
- `clean_model/export/sbml.py`: the only writer of `t2pw:noDatabaseId`. Needed for the wording and for undeclared names.
Nothing under `pwml/`, `pipeline/` or `service/` changed. The SBML writer's other caller (`sbml_for_run`) does not go through `_kept`: there, only undeclared names get the flag. Not a delivered path.

## The mark, looked at (artemisinin whole, a urea_cycle crop)
Clear: a grey "!" disc at the corner, on molecule and protein alike, distinct from the rose "+" and "?", and readable beside "?" (AaDHAADH on R1). The legend line is there and true.

## Tests
My own queued run on 2babf3ff, 16 focused files (F5, OQ-20, OQ-60, OQ-70, vision generate / payload / diagram / drawing_model, clean-model builder / sbml / kgml, the SBML layout, guard, VIS-30 and VIS-37 files):
229 passed, 1 failed (finding 2), 1 skipped, 0 survivors. No existing test edited by the branch, no golden-seam file touched.

## Not checked
- SMOKE, the golden-seam suites, the dark theme, the HTML page, the band / cell / spine styles.
- The nine older payloads ran without their Stage-0 context; the 55 payloads were not drawn, only modelled and exported.

Scripts and logs: `C:/t/vis-runs/scratch/oq/review-F5-r2/` (measure.py, synth.py, mutate.py, cross.py, topo.py, fixprobe.py, pwml.sh, shot.py).
