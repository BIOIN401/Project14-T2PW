# VIS-44: display merge by a row's own synonym list

Tree `C:/t/vr2-44`, branch `vis/vis44-synonym-merge-1205`, base 9fac29c4 (VIS-37 phase 1b). Code commits b43bd450 and e5d016b3.
Evidence: `docs/webserver/evidence/VIS-44/` (`metrics_vs37.md`, `metrics_vs_ir.md`, `metrics_vis44.json`, `metrics_base37.json`, `vis44-p1.log`, `vis44-t2.log`, `probe_lipida.py`, the scripts).
**Status: quality gate NOT met (4 worse cells, lipid-a). Needs a manager decision between the options below.**

## What changed
| file | change |
|---|---|
| `src/t2pw/vision/drawing_model.py` | after the id merge: two compound rows become one drawn node when one row's OWN `synonyms` list names the other row's name (`_norm`), and no ChEBI, KEGG or HMDB id is present on both with different values. Shared helper `absorb()` (the id merge uses it too). |
| `src/t2pw/vision/generate.py` | one key `merged_by_synonym` in the SVG/HTML `<metadata>` (approved boundary addition) |
| `src/t2pw/vision/serve.py` | `CACHE_VERSION` "3" -> "4" (approved boundary addition; svg/html bytes change) |
| `tests/test_vis44_synonym_merge.py` | 7 tests |

Rule details:
- Compounds only, like the id merge. A complex and a protein never meet; a compound never takes a protein.
- Only the row's own `synonyms` field counts (not `raw_name`, `short_name`, `common_name`).
- Other id differences (PathBank compound id, `db_id`, PubChem) are not conflicts. They are named in the note: menaquinone's note says `db_id 41675 vs 41547, pathbank_compound_id 41675 vs 41547`.
- **Chains:** pairs only, in payload order. A row takes part in at most one synonym merge. If X lists both A and B, X pairs with the first (A) and B stays apart. A -> B -> C gives one pair (A, B) and C stays apart. This is deliberate: groups would let one over-broad synonym list merge unrelated rows.
- **Location:** a merged record is still drawn once per location (same as the id merge), so a pair used in different locations is two nodes.
- Recorded as `fold_note` (tooltip), `report["merged_by_synonym"]` and the SVG metadata.

## Contract change in an existing test (reason)
`tests/test_vis37_id_merge.py::test_rows_without_ids_stay_apart_even_when_one_lists_the_other_as_a_synonym` asserted the old VIS-37 contract (no ids, synonym link: stay apart). The manager's option (b) ruling makes such a pair merge. Renamed `test_rows_without_ids_merge_only_through_a_synonym_link`: the synonym-linked pair merges (in `merged_by_synonym`, not `merged_by_id`); a pair with no synonym link and an id on one side only stays apart. No golden-seam file touched.

## Results
- **Tests** (`vis44-t2`, committed e5d016b3, clean): **384 passed, 2 skipped, 0 failed, BW_EXIT=0, survivors 0.** (First chain on b43bd450: 5 failed, all my own fixtures plus the contract change above; fixed in e5d016b3.)
- **Menaquinone:** DMK and demethylmenaquinone are ONE node (drawing nodes 44 -> 41; both names resolve to DMK). MK and menaquinone stay apart (conflicting ChEBI and KEGG). vs VIS-37 9fac29c4: crossings 2 -> 1 (auto, bands, cell), spine 7 -> 5 (4 better cells).
- **Byte identity on the 9** (vs VIS-37 phase-1b outputs, `vis37/p1b/after9`): pwml, sbml, kgml, sbgn **36 of 36 identical**. svg and html: all 18 differ only by the new metadata key `"merged_by_synonym": []`; with that key removed, 14 of 18 are identical and only menaquinone and lipid-a (svg and html) differ in the drawing. **The in-run base regen (`base9`) is invalid**: the extracted `base/src` has no `reference` dir, so svg/html raised "no reference PWML" and the compare script died (see top of `vis44-p1.log`); the comparison above is against the stored phase-1b run instead.
- **Quality** vs VIS-37 9fac29c4 (9 + irinotecan + urea_cycle + biotin, 4 styles, 48 cells): **better 4, same 40, worse 4.**
  - Better: menaquinone (all four styles' crossings or score).
  - Worse: **lipid-a, all four styles.** Crossings (12/12/12/27), backward products and overlaps are unchanged. Score 204.68 -> 207.02 (auto, bands), 235.39 -> 237.53 (cell), 360.43 -> 361.88 (spine); width 3040 -> 3089 (auto, bands), 3845 -> 3841 (cell), 3030 -> 3025 (spine); height unchanged. Nodes 115 -> 114.
  - irinotecan, urea_cycle, biotin: identical in all 12 cells, no synonym merge fired.
- **Menaquinone vs the b60a487b PWML-IR baseline:** crossings now equal (1/1/1/5 against 1/1/1/5, and the spine overlap is 1 against 0), but the score is still marginally worse: auto and bands 35.06 -> 35.71, cell 45.19 -> 46.68, spine 91.22 -> 93.06; width 2292 -> 2351 (bands), 2870 -> 2929 (cell), 1280 -> 1416 (spine); height 910 -> 988 in bands. The residual is the MK / menaquinone pair, which the conflict rule keeps apart: the drawing has 41 nodes where the IR drew 38, i.e. 3 extra, the second MK chain. It cannot be removed without merging over conflicting ChEBI/KEGG (which the PO's rule forbids), and the MK row carries the ids of the drug MK-571 (review R2-12).

## Lipid-a: which merge fired, and is it truthful
Exactly one merge, probe `probe_lipida.py` on the lipid-a payload:
- Row 26 `2,3-diacylglucosamine` (ChEBI 16942, KEGG C04824, short name "Lipid X"), own synonyms include `2,3-Diacylglucosamine 1-phosphate`.
- Row 15 `2,3-diacylglucosamine-1-phosphate`: no ids, no synonyms.
- The pair is the same kind (compound), no id conflict (row 15 has none), and row 26's own synonym list names row 15's name (case-insensitive). Kept: row 15's name is the surviving one in payload order (`2,3-diacylglucosamine-1-phosphate`, merged `2,3-diacylglucosamine`).
- **Truthful:** KEGG C04824 / ChEBI 16942 is Lipid X, which is the 1-phosphate; the paper writes it two ways in different steps (LpxH -> "2,3-diacylglucosamine" then LpxB, and LpxH -> "2,3-diacylglucosamine-1-phosphate" then LpxB). Both LpxB steps consume this one molecule. The merge removes a duplicate node of the same molecule, as menaquinone's does. It is not a distinct compound (UDP-2,3-diacylglucosamine, row 14, is not touched).
- **Why the score is worse anyway (found, partly measured):** the merge changes no crossing, backward product or overlap. It removes one node and joins two parallel LpxH -> LpxB chains into one molecule with two producer edges and two consumer edges. The layout then re-ranks that part of the graph and widens the diagram by 49 px in the bands/auto layout (the score is size- and edge-length-weighted; the unchanged crossing count means no routing got worse). I did not isolate which score term moved; `edge_length` was not captured in `metrics_vis44.json`. This is a layout-engine side effect of a truthful merge, not an identity error.

## Options (manager)
- **(a) Accept lipid-a.** The merge is truthful and the score moves by +2.3 (1.1 percent) with no crossing, overlap or backward-product change. Needs the PO to waive "0 worse" for lipid-a, as for menaquinone in VIS-37. Cost: none; the waiver count grows from the VIS-37 menaquinone one.
- **(b) Restrict the rule so lipid-a does not merge.** Named restriction: the listing row (the one whose synonym list carries the name) must itself carry no ChEBI, KEGG or HMDB id, so only an id-less row can be absorbed into a named duplicate. This keeps menaquinone (DMK has no ids) and drops lipid-a (the lister has ids). Cost: lipid-a keeps its duplicate Lipid X node (as VIS-37 and the IR baseline do), and any truthful merge where the id-rich row lists the id-less one is lost; about 5 lines and 2 tests. It is a rule shaped to a metric rather than to the biology, which is worth saying plainly.
- **(c) Fix the cause in the layout.** Find which score term moved in lipid-a and whether the layout can place a node with two producer chains without widening. That is in `render.py`/layout code, outside this task, and would change SVG bytes for pathways beyond these two. Cost: about half a day plus a re-run of the 9 x 4 metrics.
- **(d) Upstream (the PO's option d from VIS-37):** stop writing the duplicate rows and duplicate steps for one molecule in the mapper. Fixes menaquinone's MK chain and lipid-a's Lipid X at the source. It is a biology change and needs a D-xxx and a gold A/B.
- Default if nothing is decided: (a).

## What failed / dead ends
- First chain (b43bd450): 5 failed. 4 were my fixtures (the default reaction named an unlisted DMK and EnzA, so unresolved names became extra nodes); 1 was the old VIS-37 contract above.
- The in-run base9 regen (see Results). It is fixed by regenerating the base from a full checkout, or by using the stored phase-1b outputs, as done here.
- I considered grouping (merging all rows linked by synonyms) and dropped it: one over-broad synonym list would chain unrelated rows.

## Open questions
1. Lipid-a: options (a) to (d) above. Default (a).
2. The synonym rule is applied to compounds only. Proteins carry no ChEBI/KEGG/HMDB, so a same-kind protein synonym pair would merge with no id check at all; I left them out. Extending needs a stated id rule for proteins (UniProt), about 10 lines plus a re-measure of the 9.
3. A merged note shows the surviving row's name. Which name should win (the id-bearing one, or the first row) is the same open question as VIS-37's SBML duplicate rows.

Rule slips: none (no `python -`, no heredocs; probes ran through `bounded_run.py` without the heavy lock, under 2 minutes).


# Lipid-a waiver (manager ruling 2026-12-05, recorded by SM-R2)

**Ruling:** option (a). The 4 lipid-a cells (auto, bands, cell, spine) that score slightly worse than VIS-37 9fac29c4 are
waived for VIS-44.

**Reason:**
- Crossings, overlaps and backward arrows are unchanged in all 4 styles. Only the layout score moves, by about +1%
  (204.68 -> 207.02), and the width grows by 49 px.
- The one merge is biologically right. The row "2,3-diacylglucosamine" carries KEGG C04824, which is lipid X, i.e.
  2,3-diacylglucosamine 1-phosphate. Its own synonym list names "2,3-Diacylglucosamine 1-phosphate", which is exactly the name
  of the id-less row. So both rows are the same molecule, and drawing them as one node is truthful.
- Options (b) and (c) were not taken. Option (b), allowing absorption only when the listing row has no ids, would shape the
  rule to the metric rather than the biology. Option (c) is a render.py layout re-rank, which is SM-R3's area. Option (d) is
  the upstream duplicate rows, already with the PO.
