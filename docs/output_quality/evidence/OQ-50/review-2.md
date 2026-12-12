VERDICT: CHANGES
Reviewed: oq/OQ-50-one-model 8d4bc9b7..774a0c4b (compared with oq/integration edd859a2). Fresh review 2, read only, no pytest run by the reviewer.

The approach is right and the goal is met: one resolved model feeds both the drawing and the SBML, and `drawing_vs_sbml` is 0 on all 14 pathways. Two small, bounded fixes are left. Both are places shown on weaker evidence than the label says.

## Findings (most severe first)

### Blocking

**[blocking] N1. `src/t2pw/clean_model/export/sbml.py:906-931` and `:936-939`, with `src/t2pw/vision/drawing_model.py:871-880`: a borrowed place is written to the SBML with no label.**
When one end of a regulation link is drawn nowhere else, `_ends` gives it its partner's place (`via`). The SBML then declares a species in that compartment, but writes no `placeBasis` and no note, on the species or on `t2pw:interaction`. Steps and transports do carry both.
- Failure scenario (real output): the irinotecan `served.sbml` has `s_4_liver` (lopinavir) and `s_10_liver` (sorafenib) in compartment `liver`. The payload does not place either drug in the liver. "other end of the link" occurs 0 times in the file. Integration has no such species, so this unlabelled place is new with this branch.
- The same code has two wrong labels. `via` writes `shared` ("otherwise known to be in"), which is false for a borrowed place. It also replaces the partner's own `inferred`.
- A related gap: a transporter placed on the cargo's from-side (`drawing_model.py:820`) is also labelled in the model only, not in the SBML.
- Fix: `via` gives basis `inferred`. Write source/target place basis and reason on `t2pw:interaction`, and the same for the transporter. Test: a link end used by no step carries an `inferred` basis in the SBML.

**[blocking] N2. `src/t2pw/vision/drawing_model.py:601-615` and `:619-637`: B4(e) of review 1 is not fixed for the rows the pipeline really writes.**
`label()` recognises an estimate only by `compartment_source` or `state_merges`. Real default rows from the gap resolver have neither. They carry `provenance_lineage` with stage `gap_resolution`, origin `inferred`, and the text "no location evidence was retrieved for this entity; the compartment is this stage's default". They therefore count as firm, paper-stated evidence.
- Failure scenario (reproduced on the real menaquinone payload): isochorismate, DMK, MK and menaquinone are firm at "intracellular" through such rows. A step DMK -> MK with no state is placed in "intracellular" with basis `shared`, and the SBML says every participant "is otherwise known to be in" it. The brief, part C, says a default is not a statement.
- Reach: no step in the 14 test pathways rests on such a row today, so no current output is wrong. It is blocking because review 1 listed it as blocking and RESULT records it as fixed. The B4(e) test uses a row shape the gap resolver does not write.
- Fix: rows whose lineage is a `gap_resolution` default give no evidence. Rows grounded in a database are known but not firm. Add a test with the real row shape.

### Should-fix

**[should-fix] N3. `drawing_model.py:547-552`, `:1033`: the drawing no longer says that it merged two spellings of a place.** Integration drew "+1 spellings" under the lipid-a compartment names. The head draws nothing, and `location_merges` leaves out `place_also`. Only the SBML lists the other spelling.

**[should-fix] N4. `drawing_model.py:589-599`, `:951`: a state the gap resolver took from a database is labelled `stated`.** Example: `AutoState_escherichia_coliouter_membrane`. The SBML sentence would read "from the paper's biological state". Such states exist in enterobactin, ent-item6 and irinotecan_live. No step uses one today. Fix it together with N2.

**[should-fix] N5. `drawing_model.py:883-887`: the "both ends are known to be in" branch of `_ends` writes `shared` without checking `firm`.** The step rule at `:709` does check it. Same fix as N2.

**[should-fix] N6. Crossings went up on four pathways (auto view).** irinotecan 7 -> 14, irinotecan_live 1 -> 6, urea 9 -> 11 (backward arrows 3 -> 7), lipid-a 14 -> 21. I looked at the PNG pairs. The pictures are readable, about half the size, and the duplicate enzyme boxes are gone. The irinotecan rise comes mostly from a change of style (like for like, cell style is 17 -> 14) and from removing a "liver" the paper does not state for CYP3A4/5. I do not ask for a layout fix here. The brief's "no drawing worse" gate is still missed by the numbers, so the orchestrator must accept it in writing.

### Nits

- RESULT does not list the edit to `tests/test_sbml_layout.py` (a fixture lambda takes `hint=""`; no assertion changed).
- RESULT says the ceramide "Golgi apparatus" was not traced. I traced it: step 9, sphingomyelin hydrolysis, names no state. The only place sphingomyelin and ceramide share is the Golgi, so the shared rule gives it.
- `sbml.py:481-496`: `groups = {k: [k]}` and `members` are dead structure since the merge moved to the model.
- `vision/checks/output_checks.py:153-163, 531-536`: `_PLACE_ALIAS` is no longer needed after B5.
- `_drawing_vs_sbml` joins the default and the full view, so a participant missing only from the default view is not reported.

## Merge conditions (not faults of the diff)

1. `git merge-tree` against edd859a2 conflicts in 3 files: `service/final_payload_stages.py`, `vision/diagram/render.py`, `vision/drawing_model.py` (OQ-60, OQ-61, OQ-18). Keep the order `resolve_states`, then `chebi_crosscheck`, then `reaction_anchoring`.
2. The head lacks OQ-60's marks, OQ-61's ring and OQ-18's stage. "No output worse" is shown only for the unmerged head. **Run the kit again on the merged tree.** Check there that OQ-60's renderer also shows the `inferred` and `shared` bases; it marks only `pathway` and `not_stated` now.
3. The branch carries OQ-12 (`curation/*`, `pwml/ir.py`). It merges together with OQ-12 and the equivalence fixture re-record (8 known failures, 1 / 5 / 2).

Is the `sbml.py` diff minimal? No, but it is proportionate: +347/-247, mostly the exporter's own identity and place rules replaced by `resolve_model`. Only the dead grouping above can go.

## Review 1 items

| item | state |
|---|---|
| B1 one-protein wrapper, B2, B3 ids survive merges, B5 place spellings | fixed and tested; red logs fail on the parent for the stated reason |
| B4 labels of estimated places | (a)-(d) fixed. (e) fixed only for a row shape the pipeline does not write: N2 |
| S1-S9 | fixes found in the code. Red logs read for S1, S3, S6, S8, S9 |
| S10 (missing tests) | tests added with each item; the B4(e) one is not enough: N2 |

## Checked and found sound

- Errors, 14 pathways, kit outputs compared by my own script: `drawing_vs_sbml` 0 everywhere (integration: up to 65). Total errors are at or below integration on every pathway. `names` 0 everywhere.
- New error lines: lipid-a `duplicate_step` 1 -> 3 and biotin BioY are repeats already in the payload that the old output hid. irinotecan, urea, ceramide and sour-taste lines changed text only. The merge causes none of them.
- 288f8ea4 hides no loss. A separate SBML check that uses no repo code finds every payload enzyme as a modifier on its step (chlorophyll 21 of 21 steps, lipid-a 30 of 30), one compartment per reaction, and no empty compartment.
- Ids: no identifiers.org id of integration is lost on any of the 14 pathways; many are gained.
- Wrapper rule: it applies only to a single component with stoichiometry 1. The ECF transporter, LCAA and the "Unknown" placeholders keep their own names.
- Ruling 15: `ENZYME_PLACE_STEPS` is an empty frozenset with one reader and a guard test. An enzyme's place never places a step. With no evidence the output says "location not stated".
- Golden-seam files untouched. No cache, `.env` or quarantine file in the diff. Nothing changed under `pipeline/`, `mapping/`, `rag/` or `llm/prompts/`.
- Edited existing tests: all legitimate, and listed in RESULT with old and new values, apart from the one nit.
- Runner log `OQ-50-f5` on 774a0c4b: 1056, 22, 412, 149, 101 and 456 passed; golden seam 2 / 8 / 4 / 24 passed. The 6 errors are `test_equivalence_default_path` run in a shared process, a known batching fault and not a result.

## Not checked

- `OQ-50-s3` (SMOKE on the final head) had no log yet. It must be green before merge.
- The kit's `compare.md` for the nine pathways (`head9f`) did not exist. I compared the kit outputs directly.
- The merged tree: no merge was made.
- Biology against the papers, beyond the places named above.
